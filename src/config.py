"""Project-wide constants: paths, seed, traits, label maps and list prices.

Every other module imports from here so that a path or a seed is defined once.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

# --------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RAW_CSV = RAW_DIR / "essays.csv"
SPLITS_CSV = DATA_DIR / "splits.csv"
RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", ROOT / "results"))
CACHE_DIR = ROOT / "cache"
OUT_DIR = Path(os.environ.get("OUT_DIR", ROOT / "out"))  # model checkpoints (gitignored)
PROMPTS_DIR = ROOT / "src" / "prompts"

# The repo's default branch is tried first; the second URL is a fallback.
DATA_URLS = [
    "https://raw.githubusercontent.com/SenticNet/personality-detection/master/essays.csv",
    "https://raw.githubusercontent.com/SenticNet/personality-detection/main/essays.csv",
]
EXPECTED_ROWS = 2467

# --------------------------------------------------------------------------- task
SEED = 42
TRAITS = ["EXT", "NEU", "AGR", "CON", "OPN"]
TRAIT_NAMES = {
    "EXT": "Extraversion",
    "NEU": "Neuroticism",
    "AGR": "Agreeableness",
    "CON": "Conscientiousness",
    "OPN": "Openness",
}
RAW_LABEL_COLS = {t: f"c{t}" for t in TRAITS}
LABEL_MAP = {"y": 1, "n": 0}
INV_LABEL_MAP = {1: "y", 0: "n"}

SPLIT_FRACTIONS = {"train": 0.70, "val": 0.10, "test": 0.20}
# Label combinations rarer than this are pooled into one stratum so that
# stratified splitting never fails on a tiny class.
MIN_STRATUM = 5

# Every approach writes predictions in exactly this format (one row per essay per trait).
PRED_COLUMNS = ["AUTHID", "trait", "y_true", "y_pred", "score"]
INVALID = -1  # y_pred value for an LLM answer that could not be parsed (scored as wrong)

# --------------------------------------------------------------------------- prices
# Used only by src/report_table.py for the "cost per 1,000 essays" column.
# VERIFY every number on the provider's pricing page on the day you report,
# then update `checked`. Numbers here are starting points, not facts.
LLM_PRICES = {
    # key: model id as passed to --model (prefix match, longest wins)
    "gemini-3.5-flash-lite": {
        "input_per_m": 0.30, "output_per_m": 2.50,
        "source": "https://ai.google.dev/gemini-api/docs/pricing (paid standard tier)",
        "checked": "confirmed 2026-12-03",
    },
    "gemini-2.5-flash-lite": {
        "input_per_m": 0.10, "output_per_m": 0.40,
        "source": "https://ai.google.dev/gemini-api/docs/pricing (paid tier)",
        "checked": "VERIFY",
    },
    "openai/gpt-oss-120b": {
        "input_per_m": 0.15, "output_per_m": 0.60,
        "source": "https://groq.com/pricing",
        "checked": "VERIFY",
    },
}
GPU_PRICES_PER_HOUR = {
    "T4": {"usd": 0.35, "source": "typical cloud on-demand NVIDIA T4 price (e.g. GCP GPU pricing page)",
           "checked": "typical rate, Dec 2026"},
    "P100": {"usd": 1.46, "source": "typical cloud on-demand NVIDIA P100 price", "checked": "VERIFY"},
}
CPU_PRICE_PER_HOUR = {"usd": 0.10, "source": "typical 4-vCPU on-demand cloud VM", "checked": "typical rate, Dec 2026"}


def set_seed(seed: int = SEED) -> None:
    """Seed Python, NumPy and (if installed) torch. GPU kernels stay non-deterministic."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
