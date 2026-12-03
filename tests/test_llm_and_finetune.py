"""LLM plumbing with the mock client, and the long-essay helpers. No network, no GPU."""
import json

import numpy as np
import pandas as pd
import pytest

from src import config as C
from src import evaluate as E
from src import llm_eval as L
from src.data import write_preds
from src.finetune import chunk_windows, head_tail, tune_thresholds


def _essays(n=20):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"AUTHID": [f"e{i:03d}" for i in range(n)], "TEXT": [f"essay number {i}" for i in range(n)]})
    for t in C.TRAITS:
        df[t] = rng.integers(0, 2, n)
    return df


@pytest.mark.parametrize("text,ok", [
    ('{"EXT":"y","NEU":"n","AGR":"y","CON":"n","OPN":"y","reason":"x"}', True),
    ('```json\n{"EXT":"Y","NEU":"no","AGR":"y","CON":"n","OPN":"yes"}\n```', True),
    ('{"EXT":"y","NEU":"maybe","AGR":"y","CON":"n","OPN":"y"}', False),
    ('{"EXT":"y"}', False),
    ("I can't assess personality.", False),
    ("", False),
])
def test_parse_response(text, ok):
    assert (L.parse_response(text) is not None) == ok


def test_prompt_has_placeholder():
    system, user = L.load_prompt("v1")
    assert "{essay}" in user and "EXT" in system


def test_dry_run_end_to_end(tmp_path):
    essays = _essays(20)
    prov = L.MockProvider(invalid_rate=0.3, run_id=1)
    recs, complete = L.run_llm(essays, prov, "v1", 1, tmp_path / "cache")
    assert complete and len(recs) == 20
    preds = L.records_to_preds(recs, essays)
    path = write_preds("llm_mock_v1_run1", essays, preds, None, out_dir=tmp_path)
    df = E.load_preds(path)
    res = E.evaluate_approach(df, essays["AUTHID"], "mock", n_boot=50)
    n_invalid = sum(r["status"] == "invalid" for r in recs)
    assert res["n_invalid"] == n_invalid * len(C.TRAITS)
    # cache: a second pass makes no calls and returns identical records
    prov2 = L.MockProvider(invalid_rate=0.3, run_id=1)
    recs2, _ = L.run_llm(essays, prov2, "v1", 1, tmp_path / "cache")
    assert prov2._n == 0 and recs2 == recs


def test_max_calls_guard(tmp_path):
    essays = _essays(10)
    recs, complete = L.run_llm(essays, L.MockProvider(invalid_rate=0.0), "v1", 1, tmp_path, max_calls=4)
    assert not complete and len(recs) == 4


def test_head_tail():
    ids = list(range(100))
    out = head_tail(ids, 20)
    assert len(out) == 20 and out[:5] == [0, 1, 2, 3, 4] and out[-15:] == list(range(85, 100))
    assert head_tail(ids[:10], 20) == ids[:10]


def test_chunk_windows():
    ids = list(range(1000))
    w = chunk_windows(ids, 510, 128)
    assert all(len(x) <= 510 for x in w)
    assert w[0][0] == 0 and w[-1][-1] == 999
    assert w[1][0] == 510 - 128  # overlap of 128
    assert set(i for x in w for i in x) == set(ids)


def test_thresholds_in_grid():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, (100, 5))
    p = rng.random((100, 5))
    th = tune_thresholds(y, p)
    assert set(th) == set(C.TRAITS)
    assert all(0.3 <= v["threshold"] <= 0.7 for v in th.values())
