"""The only place metrics are computed. Every number in the report comes from here.

Reads every results/preds_*.csv and builds two views:
  * full_test  : all non-LLM approaches on the whole test split
  * llm_subset : every approach (LLM included) on the same LLM subset of test essays
                 -> this is the fair three-way comparison
Plus LLM run-to-run consistency (files named ..._run1 / ..._run2).

Rules enforced here:
  * missing or duplicated predictions for any expected AUTHID raise an error (no silent drops)
  * an invalid LLM answer (y_pred == -1) is scored as wrong
  * every approach must agree on y_true for every essay

CLI:
    python -m src.evaluate                       # -> results/metrics.json + printed summary
    python -m src.evaluate --subset results/llm_subset.csv --out results/metrics.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from . import config as C
from .data import split_ids

N_BOOT = 1000


# --------------------------------------------------------------------------- loading / checks
def load_preds(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"AUTHID": str, "trait": str})
    missing = set(C.PRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    df["y_true"] = df["y_true"].astype(int)
    df["y_pred"] = df["y_pred"].astype(int)
    if not df["y_true"].isin([0, 1]).all():
        raise ValueError(f"{path}: y_true must be 0/1")
    if not df["y_pred"].isin([0, 1, C.INVALID]).all():
        raise ValueError(f"{path}: y_pred must be 0, 1 or {C.INVALID} (invalid)")
    if not df["trait"].isin(C.TRAITS).all():
        raise ValueError(f"{path}: unknown trait names {set(df['trait']) - set(C.TRAITS)}")
    return df


def check_coverage(preds: pd.DataFrame, ids, name: str = "preds") -> pd.DataFrame:
    """Restrict to `ids`; raise if any (AUTHID, trait) is missing or duplicated."""
    ids = [str(i) for i in ids]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate AUTHIDs in the expected id list")
    idset = set(ids)
    sub = preds[preds["AUTHID"].isin(idset)]
    dup = sub.duplicated(["AUTHID", "trait"])
    if dup.any():
        raise ValueError(f"{name}: duplicated predictions, e.g. {sub[dup].head(3).to_dict('records')}")
    for t in C.TRAITS:
        have = set(sub.loc[sub["trait"] == t, "AUTHID"])
        miss = idset - have
        if miss:
            raise ValueError(f"{name}: {len(miss)} essays have no {t} prediction, e.g. {sorted(miss)[:3]}")
    return sub


def wide(preds: pd.DataFrame, ids, col: str) -> pd.DataFrame:
    """(AUTHID x trait) table of one column, rows in the order of `ids`."""
    return preds.pivot(index="AUTHID", columns="trait", values=col).loc[list(ids), C.TRAITS]


# --------------------------------------------------------------------------- metrics
def invalid_as_wrong(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    y = np.asarray(y_pred, dtype=int).copy()
    m = y == C.INVALID
    y[m] = 1 - np.asarray(y_true, dtype=int)[m]
    return y


def _f1_binary(yt: np.ndarray, yp: np.ndarray, cls: int) -> np.ndarray:
    """F1 for class `cls`; works on 1-D or (B, n) arrays; 0 when undefined (sklearn zero_division=0)."""
    tp = ((yp == cls) & (yt == cls)).sum(-1)
    fp = ((yp == cls) & (yt != cls)).sum(-1)
    fn = ((yp != cls) & (yt == cls)).sum(-1)
    denom = 2 * tp + fp + fn
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)


def macro_f1(yt, yp) -> np.ndarray:
    return (_f1_binary(yt, yp, 0) + _f1_binary(yt, yp, 1)) / 2


def _recall(yt, yp, cls) -> float:
    n = int((yt == cls).sum())
    return float(((yp == cls) & (yt == cls)).sum() / n) if n else float("nan")


def trait_metrics(y_true, y_pred) -> dict:
    yt = np.asarray(y_true, dtype=int)
    raw = np.asarray(y_pred, dtype=int)
    valid = raw != C.INVALID
    yp = invalid_as_wrong(yt, raw)
    pos = float(yt.mean())
    return {
        "n": int(len(yt)),
        "n_invalid": int((~valid).sum()),
        "accuracy": float((yt == yp).mean()),
        "macro_f1": float(macro_f1(yt, yp)),
        "f1_pos": float(_f1_binary(yt, yp, 1)),
        "recall_pos": _recall(yt, yp, 1),
        "recall_neg": _recall(yt, yp, 0),
        "pred_pos_rate": float(raw[valid].mean()) if valid.any() else float("nan"),
        "true_pos_rate": pos,
        "majority_acc": max(pos, 1 - pos),
    }


def bootstrap_ci(y_true, y_pred, n_boot: int = N_BOOT, seed: int = C.SEED, alpha: float = 0.05) -> dict:
    """Percentile bootstrap CI for accuracy and macro-F1 (essays resampled with replacement)."""
    yt = np.asarray(y_true, dtype=int)
    yp = invalid_as_wrong(yt, y_pred)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(yt), size=(n_boot, len(yt)))
    acc = (yt[idx] == yp[idx]).mean(1)
    f1 = macro_f1(yt[idx], yp[idx])
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    return {"accuracy_ci": [float(v) for v in np.percentile(acc, q)],
            "macro_f1_ci": [float(v) for v in np.percentile(f1, q)]}


def mcnemar_test(y_true, pred_a, pred_b) -> dict:
    """Exact McNemar test on paired correctness of two approaches on the same essays."""
    from statsmodels.stats.contingency_tables import mcnemar

    yt = np.asarray(y_true, dtype=int)
    a = invalid_as_wrong(yt, pred_a) == yt
    b = invalid_as_wrong(yt, pred_b) == yt
    table = [[int((a & b).sum()), int((a & ~b).sum())],
             [int((~a & b).sum()), int((~a & ~b).sum())]]
    res = mcnemar(table, exact=True)
    return {"both_correct": table[0][0], "only_a_correct": table[0][1],
            "only_b_correct": table[1][0], "both_wrong": table[1][1],
            "statistic": float(res.statistic), "pvalue": float(res.pvalue)}


def _kappa(a: np.ndarray, b: np.ndarray):
    if len(a) < 2:
        return None
    if len(set(a.tolist()) | set(b.tolist())) < 2:
        return None  # both raters constant and equal: kappa undefined
    k = cohen_kappa_score(a, b)
    return None if math.isnan(k) else float(k)


def consistency(run1: pd.DataFrame, run2: pd.DataFrame, ids) -> dict:
    """Agreement between two LLM runs on the same essays. Invalid answers count as disagreement."""
    ids = list(ids)
    p1 = wide(check_coverage(run1, ids, "run1"), ids, "y_pred").to_numpy()
    p2 = wide(check_coverage(run2, ids, "run2"), ids, "y_pred").to_numpy()
    valid = (p1 != C.INVALID) & (p2 != C.INVALID)
    same = (p1 == p2) & valid
    per_trait = {}
    for j, t in enumerate(C.TRAITS):
        v = valid[:, j]
        per_trait[t] = {"agreement": float(same[:, j].mean()),
                        "cohen_kappa": _kappa(p1[v, j], p2[v, j])}
    return {
        "n_essays": len(ids),
        "per_trait": per_trait,
        "mean_agreement": float(same.mean()),
        "all_five_exact_match": float(same.all(1).mean()),
        "n_invalid_run1": int((p1 == C.INVALID).sum()),
        "n_invalid_run2": int((p2 == C.INVALID).sum()),
    }


# --------------------------------------------------------------------------- views
def evaluate_approach(preds: pd.DataFrame, ids, name: str, n_boot: int = N_BOOT) -> dict:
    sub = check_coverage(preds, ids, name)
    yt = wide(sub, ids, "y_true")
    yp = wide(sub, ids, "y_pred")
    traits = {}
    for t in C.TRAITS:
        m = trait_metrics(yt[t].to_numpy(), yp[t].to_numpy())
        m.update(bootstrap_ci(yt[t].to_numpy(), yp[t].to_numpy(), n_boot=n_boot))
        traits[t] = m
    return {
        "n_essays": len(ids),
        "n_invalid": int(sum(m["n_invalid"] for m in traits.values())),
        "traits": traits,
        "mean": {k: float(np.mean([traits[t][k] for t in C.TRAITS])) for k in ("accuracy", "macro_f1")},
    }


def evaluate_view(all_preds: dict[str, pd.DataFrame], ids, n_boot: int = N_BOOT) -> dict:
    ids = [str(i) for i in ids]
    # every approach must carry the same ground truth
    truths = {n: wide(check_coverage(p, ids, n), ids, "y_true") for n, p in all_preds.items()}
    names = list(all_preds)
    for n in names[1:]:
        if not truths[n].equals(truths[names[0]]):
            raise ValueError(f"y_true differs between {names[0]} and {n}: label bug somewhere")
    view = {"n_essays": len(ids),
            "approaches": {n: evaluate_approach(p, ids, n, n_boot) for n, p in all_preds.items()},
            "mcnemar": {}}
    preds_w = {n: wide(check_coverage(p, ids, n), ids, "y_pred") for n, p in all_preds.items()}
    yt = truths[names[0]] if names else None
    for a, b in itertools.combinations(names, 2):
        view["mcnemar"][f"{a} | {b}"] = {
            t: mcnemar_test(yt[t].to_numpy(), preds_w[a][t].to_numpy(), preds_w[b][t].to_numpy())
            for t in C.TRAITS}
    return view


def is_llm(name: str) -> bool:
    return name.startswith("llm_")


def run_base(name: str) -> str | None:
    m = re.match(r"^(.*)_run(\d+)$", name)
    return m.group(1) if m else None


def discover(preds_dir: Path) -> dict[str, Path]:
    files = sorted(Path(preds_dir).glob("preds_*.csv"), key=lambda p: p.name)  # same order on every OS
    return {f.stem[len("preds_"):]: f for f in files}


def _clean(o):
    """JSON-safe: NaN -> None."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_clean(v) for v in o]
    if isinstance(o, float) and math.isnan(o):
        return None
    return o


def run(preds_dir: Path = C.RESULTS_DIR, subset: Path | None = None, out: Path | None = None,
        splits: Path = C.SPLITS_CSV, n_boot: int = N_BOOT) -> dict:
    files = discover(preds_dir)
    if not files:
        raise FileNotFoundError(f"No preds_*.csv in {preds_dir}")
    preds = {n: load_preds(p) for n, p in files.items()}
    test_ids = split_ids("test", splits)
    result: dict = {"generated_by": "src/evaluate.py", "seed": C.SEED, "n_bootstrap": n_boot,
                    "files": {n: str(p.name) for n, p in files.items()}, "views": {}, "consistency": {}}

    full = {n: p for n, p in preds.items() if not is_llm(n)}
    if full:
        result["views"]["full_test"] = evaluate_view(full, test_ids, n_boot)

    subset = Path(subset) if subset else Path(preds_dir) / "llm_subset.csv"
    if subset.exists():
        sub_ids = pd.read_csv(subset, dtype={"AUTHID": str})["AUTHID"].tolist()
        outside = set(sub_ids) - set(test_ids)
        if outside:
            raise ValueError(f"LLM subset has {len(outside)} AUTHIDs that are not in the test split")
        result["views"]["llm_subset"] = evaluate_view(preds, sub_ids, n_boot)
        groups: dict[str, list[str]] = {}
        for n in preds:
            if is_llm(n) and run_base(n):
                groups.setdefault(run_base(n), []).append(n)
        for base, names in groups.items():
            names = sorted(names)
            if len(names) >= 2:
                result["consistency"][base] = {"runs": names[:2],
                                               **consistency(preds[names[0]], preds[names[1]], sub_ids)}
    elif any(is_llm(n) for n in preds):
        raise FileNotFoundError(f"LLM predictions found but no subset file at {subset}")

    result = _clean(result)
    if out is not None:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2))
        print(f"[evaluate] wrote {out}")
    return result


def summary(result: dict) -> str:
    lines = []
    for vname, view in result["views"].items():
        lines.append(f"\n=== {vname} (n={view['n_essays']} essays) ===")
        lines.append(f"{'approach':45s} " + " ".join(f"{t:>11s}" for t in C.TRAITS) + "   mean")
        for n, a in view["approaches"].items():
            acc = " ".join(f"{a['traits'][t]['accuracy']:>5.3f}/{a['traits'][t]['macro_f1']:.3f}" for t in C.TRAITS)
            lines.append(f"{n:45s} {acc}   {a['mean']['accuracy']:.3f}/{a['mean']['macro_f1']:.3f}"
                         + (f"  invalid={a['n_invalid']}" if a["n_invalid"] else ""))
        lines.append("(cells: accuracy/macro-F1)")
    for base, c in result.get("consistency", {}).items():
        lines.append(f"\nConsistency {base}: all-five exact match {c['all_five_exact_match']:.3f}, "
                     f"mean per-trait agreement {c['mean_agreement']:.3f}")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preds-dir", type=Path, default=C.RESULTS_DIR)
    p.add_argument("--subset", type=Path, default=None, help="CSV with AUTHID column (default results/llm_subset.csv)")
    p.add_argument("--out", type=Path, default=C.RESULTS_DIR / "metrics.json")
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    a = p.parse_args(argv)
    res = run(a.preds_dir, a.subset, a.out, n_boot=a.n_boot)
    print(summary(res))


if __name__ == "__main__":
    main()
