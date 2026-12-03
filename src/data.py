"""Download, load and split the essays data. Also the shared prediction-file writer.

CLI:
    python -m src.data download            # fetch data/raw/essays.csv, check 2,467 rows
    python -m src.data split [--force]     # write data/splits.csv (refuses to overwrite)
    python -m src.data profile             # write results/data_profile.json
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C


# --------------------------------------------------------------------------- download / load
def download(force: bool = False, dest: Path = C.RAW_CSV) -> Path:
    dest = Path(dest)
    if dest.exists() and not force:
        print(f"[data] {dest} already exists, not downloading again")
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        last_err: Exception | None = None
        for url in C.DATA_URLS:
            try:
                print(f"[data] downloading {url}")
                with urllib.request.urlopen(url, timeout=120) as r:
                    blob = r.read()
                tmp = dest.with_suffix(".tmp")
                tmp.write_bytes(blob)
                tmp.replace(dest)
                last_err = None
                break
            except Exception as e:  # try the next URL
                last_err = e
                print(f"[data] failed: {e}")
        if last_err is not None:
            raise RuntimeError(f"Could not download essays.csv: {last_err}")
    n = len(load_essays(dest))
    if n != C.EXPECTED_ROWS:
        raise ValueError(f"Expected {C.EXPECTED_ROWS} rows, found {n}. Wrong file?")
    print(f"[data] OK: {n} essays in {dest}")
    return dest


def combo_string(df: pd.DataFrame) -> pd.Series:
    """5-character label combination, e.g. 'ynnyy' (order EXT NEU AGR CON OPN)."""
    return df[C.TRAITS].apply(lambda r: "".join(C.INV_LABEL_MAP[int(v)] for v in r), axis=1)


def load_essays(path: Path = C.RAW_CSV) -> pd.DataFrame:
    """Raw text, untouched apart from decoding. Labels mapped y/n -> 1/0."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m src.data download")
    raw = pd.read_csv(path, encoding="cp1252")
    raw.columns = [c.strip() for c in raw.columns]
    raw = raw.rename(columns={"#AUTHID": "AUTHID"})
    df = pd.DataFrame({
        "AUTHID": raw["AUTHID"].astype(str).str.strip(),
        "TEXT": raw["TEXT"].astype(str),
    })
    for t in C.TRAITS:
        mapped = raw[C.RAW_LABEL_COLS[t]].astype(str).str.strip().str.lower().map(C.LABEL_MAP)
        if mapped.isna().any():
            bad = raw.loc[mapped.isna(), C.RAW_LABEL_COLS[t]].unique()[:5]
            raise ValueError(f"Unexpected labels in {C.RAW_LABEL_COLS[t]}: {bad}")
        df[t] = mapped.astype(int)
    if df["AUTHID"].duplicated().any():
        raise ValueError("Duplicate AUTHIDs in essays.csv")
    df["combo"] = combo_string(df)
    return df


# --------------------------------------------------------------------------- split
def _strata(combo: pd.Series, min_count: int = C.MIN_STRATUM) -> pd.Series:
    counts = combo.map(combo.value_counts())
    return combo.where(counts >= min_count, "rare")


def make_split(df: pd.DataFrame | None = None, seed: int = C.SEED,
               out: Path = C.SPLITS_CSV, force: bool = False) -> pd.DataFrame:
    """70/10/20 train/val/test, stratified on the 5-trait label combination.

    Written once and committed. Every approach reads the same file.
    """
    out = Path(out)
    if out.exists() and not force:
        raise FileExistsError(f"{out} exists. Refusing to overwrite (use --force, and ask first).")
    df = load_essays() if df is None else df
    fr = C.SPLIT_FRACTIONS
    rest, test = train_test_split(df, test_size=fr["test"], stratify=_strata(df["combo"]),
                                  random_state=seed)
    val_share = fr["val"] / (fr["train"] + fr["val"])
    train, val = train_test_split(rest, test_size=val_share, stratify=_strata(rest["combo"]),
                                  random_state=seed)
    split = pd.concat([
        pd.DataFrame({"AUTHID": train["AUTHID"], "split": "train"}),
        pd.DataFrame({"AUTHID": val["AUTHID"], "split": "val"}),
        pd.DataFrame({"AUTHID": test["AUTHID"], "split": "test"}),
    ]).sort_values("AUTHID").reset_index(drop=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    split.to_csv(out, index=False, lineterminator="\n")
    print(f"[data] wrote {out}: " + ", ".join(f"{k}={v}" for k, v in split["split"].value_counts().items()))
    return split


def read_splits(path: Path = C.SPLITS_CSV) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m src.data split")
    s = pd.read_csv(path, dtype={"AUTHID": str})
    if s["AUTHID"].duplicated().any():
        raise ValueError("An AUTHID appears in more than one split")
    return s


def split_ids(name: str, path: Path = C.SPLITS_CSV) -> list[str]:
    """AUTHIDs of one split, read from splits.csv only (no raw data needed)."""
    s = read_splits(path)
    return s.loc[s["split"] == name, "AUTHID"].tolist()


def load_split(path: Path = C.SPLITS_CSV, essays: pd.DataFrame | None = None):
    """Return (train, val, test) DataFrames, each sorted by AUTHID."""
    essays = load_essays() if essays is None else essays
    s = read_splits(path)
    merged = essays.merge(s, on="AUTHID", how="left", validate="one_to_one")
    if merged["split"].isna().any():
        raise ValueError("Some essays are not in splits.csv; the split file does not match the data")
    if len(s) != len(essays):
        raise ValueError("splits.csv lists AUTHIDs that are not in essays.csv")
    parts = []
    for name in ("train", "val", "test"):
        parts.append(merged[merged["split"] == name].sort_values("AUTHID").reset_index(drop=True))
    return tuple(parts)


# --------------------------------------------------------------------------- predictions
def write_preds(name: str, df: pd.DataFrame, y_pred: dict, scores: dict | None = None,
                out_dir: Path | None = None) -> Path:
    """Write the shared prediction format: AUTHID, trait, y_true, y_pred, score."""
    out_dir = Path(out_dir or C.RESULTS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for t in C.TRAITS:
        frames.append(pd.DataFrame({
            "AUTHID": df["AUTHID"].to_numpy(),
            "trait": t,
            "y_true": df[t].astype(int).to_numpy(),
            "y_pred": np.asarray(y_pred[t]).astype(int),
            "score": np.asarray(scores[t], dtype=float) if scores is not None else np.nan,
        }))
    out = pd.concat(frames, ignore_index=True)[C.PRED_COLUMNS]
    path = out_dir / f"preds_{name}.csv"
    out.to_csv(path, index=False, float_format="%.6f", lineterminator="\n")
    print(f"[preds] wrote {path} ({len(df)} essays)")
    return path


# --------------------------------------------------------------------------- profile
def _length_stats(x: np.ndarray) -> dict:
    return {"mean": float(np.mean(x)), "median": float(np.median(x)),
            "p95": float(np.percentile(x, 95)), "max": int(np.max(x))}


def profile(tokenizer_id: str | None = "answerdotai/ModernBERT-base",
            out: Path = C.RESULTS_DIR / "data_profile.json") -> dict:
    essays = load_essays()
    train, val, test = load_split(essays=essays)
    tok = None
    if tokenizer_id:
        try:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(tokenizer_id)
        except Exception as e:  # transformers missing or offline: skip token stats
            print(f"[profile] skipping token stats: {e}")
    prof: dict = {"n_total": len(essays), "tokenizer": tokenizer_id if tok else None, "splits": {}}
    for name, d in [("all", essays), ("train", train), ("val", val), ("test", test)]:
        entry = {
            "n": len(d),
            "y_rate": {t: round(float(d[t].mean()), 4) for t in C.TRAITS},
            "words": _length_stats(d["TEXT"].str.split().str.len().to_numpy()),
        }
        if tok is not None:
            n_tok = np.array([len(x) for x in tok(d["TEXT"].tolist(), add_special_tokens=True)["input_ids"]])
            entry["tokens"] = _length_stats(n_tok)
            entry["tokens"]["share_fitting"] = {str(k): round(float((n_tok <= k).mean()), 4)
                                                for k in (512, 1024, 1536, 2048)}
        prof["splits"][name] = entry
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(prof, indent=2))
    print(f"[profile] wrote {out}")
    return prof


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--force", action="store_true")
    s = sub.add_parser("split")
    s.add_argument("--force", action="store_true", help="overwrite data/splits.csv (ask first!)")
    s.add_argument("--seed", type=int, default=C.SEED)
    pr = sub.add_parser("profile")
    pr.add_argument("--tokenizer", default="answerdotai/ModernBERT-base",
                    help="HF tokenizer for token-length stats; '' to skip")
    a = p.parse_args(argv)
    if a.cmd == "download":
        download(force=a.force)
    elif a.cmd == "split":
        make_split(seed=a.seed, force=a.force)
    elif a.cmd == "profile":
        profile(tokenizer_id=a.tokenizer or None)


if __name__ == "__main__":
    main()
