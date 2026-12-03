"""Step 1 baselines.

  * baseline_majority : predicts the train+val majority label for each trait (reference floor)
  * baseline_random   : stratified random guess at the train+val y-rate (reference floor)
  * baseline_tfidf    : TF-IDF (word 1-2 grams) + logistic regression, one model per trait
  * baseline_emb      : (optional, --embeddings) sentence embeddings + logistic regression

Hyper-parameters (C) are chosen by 5-fold CV on train+val only. TF-IDF sits inside the
Pipeline so it is refit in every fold. The test split is used once, for prediction.

CLI:
    python -m src.baseline                 # majority, random, tfidf
    python -m src.baseline --embeddings    # also the sentence-embedding variant
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C
from .data import load_split, write_preds

TFIDF_C_GRID = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
EMB_C_GRID = [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
LEAKAGE_ALARM = 0.70  # test accuracy above this on this task almost surely means leakage


def _cv():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=C.SEED)


def _timing(name: str, n: int, seconds: float, extra: dict | None = None) -> None:
    rec = {"approach": name, "n_essays": n, "seconds": seconds,
           "seconds_per_1000": seconds / n * 1000, "device": "cpu",
           "cpu": platform.processor() or platform.machine(), "n_cpus": os.cpu_count(),
           **(extra or {})}
    path = C.RESULTS_DIR / f"timing_{name}.json"
    path.write_text(json.dumps(rec, indent=2))


def _alarm(name: str, test: pd.DataFrame, preds: dict) -> None:
    for t in C.TRAITS:
        acc = float((test[t].to_numpy() == preds[t]).mean())
        if acc > LEAKAGE_ALARM:
            print(f"!!! [{name}] {t} test accuracy {acc:.3f} > {LEAKAGE_ALARM}: STOP and look for leakage !!!")


# --------------------------------------------------------------------------- trivial baselines
def trivial(trainval: pd.DataFrame, test: pd.DataFrame) -> None:
    maj = {t: np.full(len(test), int(trainval[t].mean() >= 0.5)) for t in C.TRAITS}
    write_preds("baseline_majority", test, maj)
    _timing("baseline_majority", len(test), 0.0)

    rng = np.random.default_rng(C.SEED)
    rnd, score = {}, {}
    for t in C.TRAITS:
        p = float(trainval[t].mean())
        rnd[t] = (rng.random(len(test)) < p).astype(int)
        score[t] = np.full(len(test), p)
    write_preds("baseline_random", test, rnd, score)
    _timing("baseline_random", len(test), 0.0)


# --------------------------------------------------------------------------- TF-IDF + LR
def tfidf_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, max_features=50_000)),
        ("lr", LogisticRegression(max_iter=5000, random_state=C.SEED)),
    ])


def run_tfidf(trainval: pd.DataFrame, test: pd.DataFrame) -> None:
    models, cv_log = {}, {}
    for t in C.TRAITS:
        gs = GridSearchCV(tfidf_pipeline(), {"lr__C": TFIDF_C_GRID}, scoring="f1_macro",
                          cv=_cv(), n_jobs=-1, refit=True)
        t0 = time.perf_counter()
        gs.fit(trainval["TEXT"], trainval[t])
        cvr = gs.cv_results_
        cv_log[t] = {
            "best_C": gs.best_params_["lr__C"],
            "cv_macro_f1_mean": float(gs.best_score_),
            "cv_macro_f1_std": float(cvr["std_test_score"][gs.best_index_]),
            "grid": {str(c): float(m) for c, m in zip(TFIDF_C_GRID, cvr["mean_test_score"])},
            "fit_seconds": time.perf_counter() - t0,
        }
        models[t] = gs.best_estimator_
        print(f"[tfidf] {t}: best C={cv_log[t]['best_C']}  CV macro-F1={gs.best_score_:.3f}")
    (C.RESULTS_DIR / "baseline_tfidf_cv.json").write_text(json.dumps(cv_log, indent=2))

    # test set: used once, threshold 0.5 (no tuning)
    t0 = time.perf_counter()
    scores = {t: models[t].predict_proba(test["TEXT"])[:, 1] for t in C.TRAITS}
    secs = time.perf_counter() - t0
    preds = {t: (scores[t] >= 0.5).astype(int) for t in C.TRAITS}
    write_preds("baseline_tfidf", test, preds, scores)
    _timing("baseline_tfidf", len(test), secs, {"includes": "TF-IDF transform + 5 LR predict_proba"})
    _alarm("baseline_tfidf", test, preds)


# --------------------------------------------------------------------------- embeddings + LR
def _chunk_words(text: str, size: int) -> list[str]:
    words = text.split()
    return [" ".join(words[i:i + size]) for i in range(0, max(len(words), 1), size)] or [""]


def embed(df: pd.DataFrame, model_name: str, tag: str, chunk_words: int = 200) -> tuple[np.ndarray, float]:
    """Mean of chunk embeddings per essay (chunks of ~200 words fit the 384-token encoder limit).

    Cached in cache/emb/<model>_<tag>.npz keyed by AUTHID order.
    """
    cache = C.CACHE_DIR / "emb" / f"{model_name.replace('/', '__')}_{tag}.npz"
    ids = df["AUTHID"].to_numpy().astype(str)
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if np.array_equal(z["ids"], ids):
            return z["X"], float(z["seconds"])
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    t0 = time.perf_counter()
    chunks, owner = [], []
    for i, txt in enumerate(df["TEXT"]):
        cs = _chunk_words(txt, chunk_words)
        chunks += cs
        owner += [i] * len(cs)
    E = model.encode(chunks, batch_size=32, show_progress_bar=True, normalize_embeddings=True,
                     convert_to_numpy=True)
    owner = np.array(owner)
    X = np.zeros((len(df), E.shape[1]), dtype=np.float32)
    np.add.at(X, owner, E)
    X /= np.bincount(owner, minlength=len(df))[:, None]
    secs = time.perf_counter() - t0
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, X=X, ids=ids, seconds=secs)
    return X, secs


def run_embeddings(trainval: pd.DataFrame, test: pd.DataFrame, model_name: str) -> None:
    Xtv, _ = embed(trainval, model_name, "trainval")
    Xte, enc_secs = embed(test, model_name, "test")
    models, cv_log = {}, {}
    for t in C.TRAITS:
        pipe = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=5000, random_state=C.SEED))])
        gs = GridSearchCV(pipe, {"lr__C": EMB_C_GRID}, scoring="f1_macro", cv=_cv(), n_jobs=-1)
        gs.fit(Xtv, trainval[t])
        models[t] = gs.best_estimator_
        cv_log[t] = {"best_C": gs.best_params_["lr__C"], "cv_macro_f1_mean": float(gs.best_score_)}
        print(f"[emb] {t}: best C={cv_log[t]['best_C']}  CV macro-F1={gs.best_score_:.3f}")
    (C.RESULTS_DIR / "baseline_emb_cv.json").write_text(json.dumps({"model": model_name, **cv_log}, indent=2))
    t0 = time.perf_counter()
    scores = {t: models[t].predict_proba(Xte)[:, 1] for t in C.TRAITS}
    secs = time.perf_counter() - t0 + enc_secs
    preds = {t: (scores[t] >= 0.5).astype(int) for t in C.TRAITS}
    write_preds("baseline_emb", test, preds, scores)
    import torch

    dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    rec = {"approach": "baseline_emb", "n_essays": len(test), "seconds": secs,
           "seconds_per_1000": secs / len(test) * 1000, "device": dev, "model": model_name,
           "includes": "sentence encoding of test essays + LR"}
    (C.RESULTS_DIR / "timing_baseline_emb.json").write_text(json.dumps(rec, indent=2))
    _alarm("baseline_emb", test, preds)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--skip-tfidf", action="store_true")
    p.add_argument("--embeddings", action="store_true", help="also run sentence embeddings + LR")
    p.add_argument("--emb-model", default="sentence-transformers/all-mpnet-base-v2")
    a = p.parse_args(argv)
    C.set_seed()
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    train, val, test = load_split()
    trainval = pd.concat([train, val], ignore_index=True)  # baselines tune by CV, so val joins train
    trivial(trainval, test)
    if not a.skip_tfidf:
        run_tfidf(trainval, test)
    if a.embeddings:
        run_embeddings(trainval, test, a.emb_model)


if __name__ == "__main__":
    main()
