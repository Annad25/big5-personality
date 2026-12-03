"""Build the results tables for the report from results/metrics.json and the timing/usage logs.

Writes results/results_table.md and results/costs.json. Run src.evaluate first.

    python -m src.report_table
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from . import config as C


def display_name(name: str) -> str:
    fixed = {
        "baseline_majority": "Majority class (reference)",
        "baseline_random": "Random guess (reference)",
        "baseline_tfidf": "Baseline: TF-IDF + LR",
        "baseline_emb": "Baseline: sentence embeddings + LR",
    }
    if name in fixed:
        return fixed[name]
    if name.startswith("finetuned_"):
        return "Fine-tuned: " + name[len("finetuned_"):]
    if name.startswith("llm_"):
        return "Large LLM: " + name[len("llm_"):]
    return name


def _lookup_llm_price(model_id: str) -> dict | None:
    keys = [k for k in C.LLM_PRICES if model_id == k or model_id.startswith(k) or model_id.endswith(k)]
    return C.LLM_PRICES[max(keys, key=len)] if keys else None


def _gpu_key(device: str) -> str | None:
    for k in C.GPU_PRICES_PER_HOUR:
        if k.lower() in (device or "").lower():
            return k
    return None


def cost_of(name: str, rdir: Path) -> dict:
    """Cost per 1,000 essays (USD) with its basis spelled out."""
    if name.startswith("llm_"):
        f = rdir / f"llm_usage_{name}.csv"
        if not f.exists():
            return {"usd_per_1000": None, "basis": f"missing {f.name}"}
        u = pd.read_csv(f)
        model_id = str(u["model_id"].iloc[0])
        price = _lookup_llm_price(model_id)
        mean_in, mean_out = float(u["input_tokens"].mean()), float(u["billable_output_tokens"].mean())
        if price is None:
            return {"usd_per_1000": None, "model_id": model_id, "mean_input_tokens": mean_in,
                    "mean_billable_output_tokens": mean_out, "basis": "no list price in config.LLM_PRICES"}
        usd = (mean_in * price["input_per_m"] + mean_out * price["output_per_m"]) / 1e6 * 1000
        return {"usd_per_1000": usd, "model_id": model_id, "mean_input_tokens": mean_in,
                "mean_billable_output_tokens": mean_out, "price": price,
                "basis": f"{mean_in:.0f} in + {mean_out:.0f} out tokens/essay at USD {price['input_per_m']} / "
                         f"{price['output_per_m']} per M tokens (paid list price, {price['checked']})"}
    f = rdir / f"timing_{name}.json"
    if not f.exists():
        return {"usd_per_1000": None, "basis": f"missing {f.name}"}
    t = json.loads(f.read_text())
    secs = float(t["seconds_per_1000"])
    gk = _gpu_key(t.get("device", ""))
    if gk:
        price = C.GPU_PRICES_PER_HOUR[gk]
        out = {"usd_per_1000": secs * price["usd"] / 3600, "seconds_per_1000": secs, "device": t["device"],
               "price": price, "basis": f"{secs:.0f} s per 1,000 essays on {gk} at USD {price['usd']}/h ({price['checked']})"}
        log = rdir / f"train_log_{name[len('finetuned_'):]}.json"
        if log.exists():
            tr = json.loads(log.read_text())["train_seconds"]
            out["one_time_training_usd"] = tr * price["usd"] / 3600
            out["train_seconds"] = tr
        return out
    price = C.CPU_PRICE_PER_HOUR
    return {"usd_per_1000": secs * price["usd"] / 3600, "seconds_per_1000": secs, "device": "cpu",
            "price": price, "basis": f"{secs:.1f} s per 1,000 essays on CPU at USD {price['usd']}/h ({price['checked']})"}


def _usd(x) -> str:
    if x is None:
        return "n/a"
    if x < 0.01:
        return f"USD {x:.4f}"
    return f"USD {x:.2f}"


def five(a: dict, key: str) -> str:
    return " / ".join(f"{a['traits'][t][key]:.2f}" for t in C.TRAITS)


def main_table(view: dict, costs: dict) -> list[str]:
    lines = ["| Approach | Essays tested | Accuracy (EXT / NEU / AGR / CON / OPN) | Macro-F1 (EXT / NEU / AGR / CON / OPN) | Mean acc / F1 | Cost per 1,000 essays |",
             "|---|---|---|---|---|---|"]
    for n, a in view["approaches"].items():
        c = costs.get(n, {})
        cost = _usd(c.get("usd_per_1000"))
        if c.get("one_time_training_usd") is not None:
            cost += f" (+{_usd(c['one_time_training_usd'])} one-time training)"
        inv = f" ({a['n_invalid']} invalid answers counted wrong)" if a["n_invalid"] else ""
        lines.append(f"| {display_name(n)} | {a['n_essays']}{inv} | {five(a, 'accuracy')} | {five(a, 'macro_f1')} | "
                     f"{a['mean']['accuracy']:.3f} / {a['mean']['macro_f1']:.3f} | {cost} |")
    return lines


def ci_table(view: dict) -> list[str]:
    lines = ["| Approach | Trait | Accuracy [95% CI] | Macro-F1 [95% CI] | Majority acc | Pred. y-rate |",
             "|---|---|---|---|---|---|"]
    for n, a in view["approaches"].items():
        for t in C.TRAITS:
            m = a["traits"][t]
            lines.append(f"| {display_name(n)} | {t} | {m['accuracy']:.3f} [{m['accuracy_ci'][0]:.3f}, {m['accuracy_ci'][1]:.3f}] | "
                         f"{m['macro_f1']:.3f} [{m['macro_f1_ci'][0]:.3f}, {m['macro_f1_ci'][1]:.3f}] | "
                         f"{m['majority_acc']:.3f} | {m['pred_pos_rate']:.2f} |")
    return lines


def mcnemar_table(view: dict) -> list[str]:
    lines = ["| Comparison | " + " | ".join(C.TRAITS) + " |", "|---|" + "---|" * len(C.TRAITS)]
    for pair, res in view["mcnemar"].items():
        a, b = pair.split(" | ")
        if any(x in ("baseline_majority", "baseline_random") for x in (a, b)):
            continue
        cells = []
        for t in C.TRAITS:
            r = res[t]
            cells.append(f"p={r['pvalue']:.3f} ({r['only_a_correct']}:{r['only_b_correct']})")
        lines.append(f"| {display_name(a)} vs {display_name(b)} | " + " | ".join(cells) + " |")
    lines.append("\nCells: exact McNemar p-value (essays only the first got right : only the second got right). "
                 "No correction for multiple comparisons.")
    return lines


def build(metrics_path: Path, rdir: Path) -> str:
    m = json.loads(metrics_path.read_text())
    names = set()
    for v in m["views"].values():
        names |= set(v["approaches"])
    costs = {n: cost_of(n, rdir) for n in sorted(names)}
    (rdir / "costs.json").write_text(json.dumps(costs, indent=2))

    titles = {"full_test": "Full test split (baselines and fine-tuned model)",
              "llm_subset": "LLM subset: all approaches on the same test essays (the fair comparison)"}
    out = ["# Results", "",
           "Generated by `python -m src.report_table` from `results/metrics.json` "
           "(itself from `python -m src.evaluate`). Do not edit by hand.", ""]
    for vname, view in m["views"].items():
        out += [f"## {titles.get(vname, vname)}", ""] + main_table(view, costs) + [""]
        if vname == "llm_subset":
            for base, c in m.get("consistency", {}).items():
                per = ", ".join(f"{t} {c['per_trait'][t]['agreement']:.2f}" for t in C.TRAITS)
                out.append(f"**LLM consistency ({base}, two runs, {c['n_essays']} essays):** all five traits "
                           f"identical in {c['all_five_exact_match']:.1%} of essays; per-trait agreement {per} "
                           f"(mean {c['mean_agreement']:.2f}).")
            out.append("")
    out += ["Accuracy and F1 cells are in the order EXT / NEU / AGR / CON / OPN. F1 is macro-F1 "
            "(average of the F1 for 'y' and for 'n'), so always predicting one class scores about 0.33.", ""]
    for vname, view in m["views"].items():
        out += [f"## Confidence intervals: {vname}", "", "Bootstrap, 1,000 resamples, seed 42.", ""] + ci_table(view) + [""]
        out += [f"## Paired tests: {vname}", ""] + mcnemar_table(view) + [""]
    out += ["## Cost basis", ""]
    for n, c in costs.items():
        out.append(f"- {display_name(n)}: {c.get('basis')}")
    return "\n".join(out) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--metrics", type=Path, default=C.RESULTS_DIR / "metrics.json")
    p.add_argument("--out", type=Path, default=C.RESULTS_DIR / "results_table.md")
    a = p.parse_args(argv)
    text = build(a.metrics, a.metrics.parent)
    a.out.write_text(text, encoding="utf-8")
    print(text)
    print(f"[report] wrote {a.out}")


if __name__ == "__main__":
    main()
