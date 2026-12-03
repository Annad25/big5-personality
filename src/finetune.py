"""Step 2: fine-tune a small encoder, one 5-label multi-label head.

Long essays (median ~750 tokens, max ~3,300):
  * headtail (default): long-context encoder (Ettin / ModernBERT, 8k context) with max_len 1536,
    which fits 98.5% of essays whole. The rest keep the first 25% and last 75% of the token
    budget (head+tail truncation, Sun et al. 2019, "How to Fine-Tune BERT for Text Classification").
  * chunk: for 512-token models (RoBERTa). Overlapping windows; every window inherits the
    essay's labels in training; at inference the window logits are averaged per essay.

Model selection uses the validation split only (best epoch by val macro-F1, early stopping,
one decision threshold per trait tuned on val). The test split is predicted once, in `predict`.

CLI:
    python -m src.finetune train   --model jhu-clsp/ettin-encoder-150m --max-len 1536
    python -m src.finetune predict --model jhu-clsp/ettin-encoder-150m --max-len 1536
    python -m src.finetune all     --model ...            # train then predict
    python -m src.finetune train --model jhu-clsp/ettin-encoder-150m --limit 32 --cpu --epochs 1   # smoke test
    python -m src.finetune all --model FacebookAI/roberta-base --mode chunk --max-len 512 --stride 128
"""
from __future__ import annotations

import os

# Kaggle gives two T4s; ModernBERT misbehaves under DataParallel. Must be set before torch import.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import argparse
import inspect
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .data import load_split, write_preds

HEAD_FRAC = 0.25
THRESH_GRID = np.round(np.arange(0.30, 0.7001, 0.02), 2)


# --------------------------------------------------------------------------- pure helpers (tested)
def head_tail(ids, budget: int, head_frac: float = HEAD_FRAC) -> list[int]:
    """Keep the first head_frac*budget and the last (1-head_frac)*budget tokens."""
    ids = list(ids)
    if len(ids) <= budget:
        return ids
    head = int(budget * head_frac)
    tail = budget - head
    return ids[:head] + ids[len(ids) - tail:]


def chunk_windows(ids, budget: int, stride: int) -> list[list[int]]:
    """Windows of `budget` tokens; consecutive windows overlap by `stride` tokens; last window ends at the end."""
    ids = list(ids)
    if len(ids) <= budget:
        return [ids]
    if not 0 <= stride < budget:
        raise ValueError("stride must be in [0, budget)")
    step = budget - stride
    out, start = [], 0
    while True:
        out.append(ids[start:start + budget])
        if start + budget >= len(ids):
            return out
        start += step


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def macro_f1_binary(y, p) -> float:
    from sklearn.metrics import f1_score

    return float(f1_score(y, p, average="macro", labels=[0, 1], zero_division=0))


def tune_thresholds(y: np.ndarray, probs: np.ndarray) -> dict:
    """One threshold per trait, chosen on VALIDATION data only. Ties go to the value nearest 0.5."""
    out = {}
    for j, t in enumerate(C.TRAITS):
        scored = [(macro_f1_binary(y[:, j], (probs[:, j] >= th).astype(int)), -abs(th - 0.5), th)
                  for th in THRESH_GRID]
        best = max(scored)
        out[t] = {"threshold": float(best[2]), "val_macro_f1": best[0],
                  "val_macro_f1_at_0.5": macro_f1_binary(y[:, j], (probs[:, j] >= 0.5).astype(int))}
    return out


def short_name(model_id: str) -> str:
    return model_id.rstrip("/").split("/")[-1]


def run_name(a) -> str:
    if a.name:
        return a.name
    n = f"{short_name(a.model)}_{a.mode}{a.max_len}_s{a.seed}"
    return n + ("_smoke" if a.limit else "")


def results_dir(a) -> Path:
    d = C.RESULTS_DIR / "smoke" if a.limit else C.RESULTS_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d


# --------------------------------------------------------------------------- HF plumbing
def make_training_args(**kw):
    """Build TrainingArguments, adapting to the installed transformers version (v4 or v5 names)."""
    from transformers import TrainingArguments

    params = inspect.signature(TrainingArguments.__init__).parameters
    if "train_sampling_strategy" in kw and "train_sampling_strategy" not in params:
        if kw.pop("train_sampling_strategy") == "group_by_length" and "group_by_length" in params:
            kw["group_by_length"] = True
    if "eval_strategy" in kw and "eval_strategy" not in params:
        kw["evaluation_strategy"] = kw.pop("eval_strategy")
    ws = kw.get("warmup_steps")
    if isinstance(ws, float) and ws < 1 and "warmup_ratio" in params:
        kw["warmup_ratio"] = kw.pop("warmup_steps")  # v4: ratio lives in its own argument
    if "use_cpu" in kw and "use_cpu" not in params:
        kw["no_cuda"] = kw.pop("use_cpu")
    unknown = [k for k in kw if k not in params]
    if unknown:
        print(f"[finetune] WARNING: TrainingArguments does not accept {unknown}; dropped")
        for k in unknown:
            kw.pop(k)
    return TrainingArguments(**kw)


def make_trainer(**kw):
    from transformers import Trainer

    params = inspect.signature(Trainer.__init__).parameters
    if "processing_class" not in params and "processing_class" in kw:
        kw["tokenizer"] = kw.pop("processing_class")
    return Trainer(**kw)


def special_tokens(tok) -> tuple[list[int], list[int]]:
    """(prefix, suffix) special-token ids the tokenizer wraps a single text with, e.g. [CLS] ... [SEP].

    Found by comparing a probe text encoded with and without special tokens, so it works for
    any tokenizer and any transformers version (v5 tokenizers dropped
    build_inputs_with_special_tokens / num_special_tokens_to_add).
    """
    probe = "personality essay probe"
    bare = tok(probe, add_special_tokens=False)["input_ids"]
    full = tok(probe, add_special_tokens=True)["input_ids"]
    for i in range(len(full) - len(bare) + 1):
        if full[i:i + len(bare)] == bare:
            return list(full[:i]), list(full[i + len(bare):])
    raise ValueError("Could not locate special tokens for this tokenizer")


def encode(df: pd.DataFrame, tok, max_len: int, mode: str, stride: int):
    """Tokenise essays -> (datasets.Dataset, essay index per row, stats)."""
    from datasets import Dataset

    prefix, suffix = special_tokens(tok)
    budget = max_len - len(prefix) - len(suffix)
    enc = tok(df["TEXT"].tolist(), add_special_tokens=False, truncation=False)["input_ids"]
    labels = df[C.TRAITS].to_numpy(dtype=np.float32)
    rows = {"input_ids": [], "attention_mask": [], "labels": []}
    owner, n_long = [], 0
    for i, ids in enumerate(enc):
        n_long += len(ids) > budget
        pieces = [head_tail(ids, budget)] if mode == "headtail" else chunk_windows(ids, budget, stride)
        for piece in pieces:
            full = prefix + list(piece) + suffix
            rows["input_ids"].append(full)
            rows["attention_mask"].append([1] * len(full))
            rows["labels"].append([float(v) for v in labels[i]])
            owner.append(i)
    stats = {"n_essays": len(df), "n_rows": len(owner), "n_over_budget": int(n_long),
             "share_over_budget": n_long / max(len(df), 1), "budget_tokens": budget}
    return Dataset.from_dict(rows), np.array(owner), stats


def essay_logits(trainer, ds, owner: np.ndarray, n_essays: int) -> np.ndarray:
    out = trainer.predict(ds)
    logits = out.predictions[0] if isinstance(out.predictions, tuple) else out.predictions
    logits = np.asarray(logits, dtype=np.float64)
    sums = np.zeros((n_essays, logits.shape[1]))
    np.add.at(sums, owner, logits)
    return sums / np.bincount(owner, minlength=n_essays)[:, None]


def compute_metrics(eval_pred):
    logits = eval_pred.predictions[0] if isinstance(eval_pred.predictions, tuple) else eval_pred.predictions
    y = np.asarray(eval_pred.label_ids).astype(int)
    p = (sigmoid(np.asarray(logits)) >= 0.5).astype(int)
    f1s = [macro_f1_binary(y[:, j], p[:, j]) for j in range(y.shape[1])]
    out = {"macro_f1": float(np.mean(f1s)), "accuracy": float((y == p).mean())}
    out.update({f"f1_{t}": f for t, f in zip(C.TRAITS, f1s)})
    return out


def env_info() -> dict:
    import torch
    import transformers

    info = {"python": sys.version.split()[0], "platform": platform.platform(),
            "torch": torch.__version__, "transformers": transformers.__version__,
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    for mod in ("accelerate", "datasets", "sklearn", "numpy", "pandas"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            info[mod] = None
    return info


def _use_gpu(a) -> bool:
    import torch

    return torch.cuda.is_available() and not a.cpu


# --------------------------------------------------------------------------- train
def train(a) -> None:
    import torch
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              DataCollatorWithPadding, EarlyStoppingCallback)
    from transformers import set_seed as hf_set_seed

    C.set_seed(a.seed)
    hf_set_seed(a.seed)
    name, rdir = run_name(a), results_dir(a)
    run_dir = C.OUT_DIR / name
    gpu = _use_gpu(a)
    if gpu and torch.cuda.device_count() > 1:
        print("[finetune] WARNING: more than one GPU visible; set CUDA_VISIBLE_DEVICES=0")

    train_df, val_df, _ = load_split()  # test is not touched here
    if a.limit:
        train_df = train_df.sample(n=min(a.limit, len(train_df)), random_state=a.seed).reset_index(drop=True)
        val_df = val_df.sample(n=min(a.limit, len(val_df)), random_state=a.seed).reset_index(drop=True)

    tok = AutoTokenizer.from_pretrained(a.model)
    train_ds, _, train_stats = encode(train_df, tok, a.max_len, a.mode, a.stride)
    val_ds, val_owner, val_stats = encode(val_df, tok, a.max_len, a.mode, a.stride)
    print(f"[finetune] train rows {train_stats}  val rows {val_stats}")

    model = AutoModelForSequenceClassification.from_pretrained(
        a.model, num_labels=len(C.TRAITS), problem_type="multi_label_classification",
        attn_implementation=a.attn,  # sdpa: T4 has no FlashAttention 2
        id2label=dict(enumerate(C.TRAITS)), label2id={t: i for i, t in enumerate(C.TRAITS)})

    args = make_training_args(
        output_dir=str(run_dir / "checkpoints"),
        per_device_train_batch_size=a.batch_size, per_device_eval_batch_size=a.batch_size * 2,
        gradient_accumulation_steps=a.grad_accum, learning_rate=a.lr, num_train_epochs=a.epochs,
        warmup_steps=a.warmup, weight_decay=0.01,
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=2, save_only_model=True,
        load_best_model_at_end=True, metric_for_best_model="macro_f1", greater_is_better=True,
        train_sampling_strategy="group_by_length",
        gradient_checkpointing=gpu and not a.no_grad_ckpt, fp16=gpu, use_cpu=not gpu,
        logging_steps=20, report_to="none", seed=a.seed, data_seed=a.seed,
    )
    trainer = make_trainer(
        model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
        processing_class=tok, data_collator=DataCollatorWithPadding(tok),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=a.patience)],
    )
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    trainer.train()
    train_secs = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated() / 2**30 if gpu else None

    best_dir = run_dir / "best"
    trainer.save_model(str(best_dir))
    tok.save_pretrained(str(best_dir))

    # validation predictions from the best checkpoint -> thresholds (val only)
    val_logits = essay_logits(trainer, val_ds, val_owner, len(val_df))
    if not np.isfinite(val_logits).all():
        raise FloatingPointError("Non-finite logits on validation. Try --attn eager, check padding.")
    val_probs = sigmoid(val_logits)
    thresholds = tune_thresholds(val_df[C.TRAITS].to_numpy(), val_probs)
    (rdir / f"thresholds_{name}.json").write_text(json.dumps(thresholds, indent=2))
    pd.DataFrame({"AUTHID": val_df["AUTHID"], **{t: val_probs[:, j] for j, t in enumerate(C.TRAITS)}}) \
        .to_csv(rdir / f"val_probs_{name}.csv", index=False, float_format="%.6f")

    log = {
        "name": name, "args": vars(a), "env": env_info(),
        "train_seconds": train_secs, "peak_gpu_mem_gb": peak_gb,
        "best_metric_val_macro_f1": trainer.state.best_metric,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "epochs_run": trainer.state.epoch,
        "encode_stats": {"train": train_stats, "val": val_stats},
        "thresholds": thresholds,
        "log_history": trainer.state.log_history,
        "note": "GPU training is not bit-for-bit deterministic even with a fixed seed.",
    }
    (rdir / f"train_log_{name}.json").write_text(json.dumps(log, indent=2, default=str))
    print(f"[finetune] trained {name} in {train_secs/60:.1f} min; best val macro-F1 {trainer.state.best_metric}")
    print("[finetune] thresholds: " + ", ".join(f"{t}={v['threshold']}" for t, v in thresholds.items()))


# --------------------------------------------------------------------------- predict (test, once)
def predict(a) -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

    C.set_seed(a.seed)
    name, rdir = run_name(a), results_dir(a)
    best_dir = C.OUT_DIR / name / "best"
    if not best_dir.exists():
        raise FileNotFoundError(f"{best_dir} not found; run `train` first")
    thr_path = rdir / f"thresholds_{name}.json"
    thresholds = json.loads(thr_path.read_text())
    gpu = _use_gpu(a)

    _, _, test_df = load_split()
    if a.limit:
        test_df = test_df.head(a.limit).reset_index(drop=True)
    tok = AutoTokenizer.from_pretrained(str(best_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(best_dir), attn_implementation=a.attn)
    args = make_training_args(output_dir=str(C.OUT_DIR / name / "predict"),
                              per_device_eval_batch_size=a.batch_size * 2, fp16=gpu, use_cpu=not gpu,
                              report_to="none", seed=a.seed)
    trainer = make_trainer(model=model, args=args, processing_class=tok,
                           data_collator=DataCollatorWithPadding(tok))

    if gpu:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    ds, owner, stats = encode(test_df, tok, a.max_len, a.mode, a.stride)
    logits = essay_logits(trainer, ds, owner, len(test_df))
    if gpu:
        torch.cuda.synchronize()
    secs = time.perf_counter() - t0
    if not np.isfinite(logits).all():
        raise FloatingPointError("Non-finite test logits")

    probs = sigmoid(logits)
    scores = {t: probs[:, j] for j, t in enumerate(C.TRAITS)}
    preds = {t: (probs[:, j] >= thresholds[t]["threshold"]).astype(int) for j, t in enumerate(C.TRAITS)}
    write_preds(f"finetuned_{name}", test_df, preds, scores, out_dir=rdir)
    timing = {"approach": f"finetuned_{name}", "n_essays": len(test_df), "seconds": secs,
              "seconds_per_1000": secs / len(test_df) * 1000,
              "device": torch.cuda.get_device_name(0) if gpu else "cpu",
              "includes": "tokenisation + forward pass, batch size %d, fp16=%s" % (a.batch_size * 2, gpu),
              "encode_stats": stats, "env": env_info()}
    (rdir / f"timing_finetuned_{name}.json").write_text(json.dumps(timing, indent=2))
    print(f"[finetune] predicted {len(test_df)} test essays in {secs:.1f}s ({timing['seconds_per_1000']:.1f}s / 1,000)")


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["train", "predict", "all"])
    p.add_argument("--model", default="jhu-clsp/ettin-encoder-150m")
    p.add_argument("--name", default=None, help="run name (default: <model>_<mode><len>_s<seed>)")
    p.add_argument("--mode", choices=["headtail", "chunk"], default="headtail")
    p.add_argument("--max-len", type=int, default=1536)
    p.add_argument("--stride", type=int, default=128, help="window overlap in chunk mode")
    p.add_argument("--epochs", type=float, default=4)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--warmup", type=float, default=0.1, help="<1 means a fraction of total steps")
    p.add_argument("--patience", type=int, default=1)
    p.add_argument("--attn", default="sdpa", help="sdpa | eager")
    p.add_argument("--seed", type=int, default=C.SEED)
    p.add_argument("--limit", type=int, default=0, help="smoke test: use N train/val/test essays")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--no-grad-ckpt", action="store_true")
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.cmd in ("train", "all"):
        train(a)
    if a.cmd in ("predict", "all"):
        predict(a)


if __name__ == "__main__":
    main()
