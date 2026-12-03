"""Split checks. Skipped until `python -m src.data download` has been run."""
import pandas as pd
import pytest

from src import config as C
from src import data as D

needs_data = pytest.mark.skipif(not C.RAW_CSV.exists(), reason="run `python -m src.data download` first")


@needs_data
def test_load_essays():
    df = D.load_essays()
    assert len(df) == C.EXPECTED_ROWS
    assert set(df[C.TRAITS].stack().unique()) <= {0, 1}
    assert df["combo"].str.len().eq(5).all()


@needs_data
def test_split_is_deterministic(tmp_path):
    a = D.make_split(out=tmp_path / "a.csv")
    b = D.make_split(out=tmp_path / "b.csv")
    assert (tmp_path / "a.csv").read_bytes() == (tmp_path / "b.csv").read_bytes()
    assert a.equals(b)


@needs_data
def test_refuses_overwrite(tmp_path):
    D.make_split(out=tmp_path / "s.csv")
    with pytest.raises(FileExistsError):
        D.make_split(out=tmp_path / "s.csv")


@needs_data
def test_split_properties(tmp_path):
    path = C.SPLITS_CSV if C.SPLITS_CSV.exists() else tmp_path / "s.csv"
    if not path.exists():
        D.make_split(out=path)
    essays = D.load_essays()
    s = pd.read_csv(path, dtype={"AUTHID": str})
    assert len(s) == C.EXPECTED_ROWS
    assert not s["AUTHID"].duplicated().any()  # no AUTHID in two splits
    assert set(s["AUTHID"]) == set(essays["AUTHID"])
    parts = D.load_split(path, essays)
    assert sum(len(p) for p in parts) == C.EXPECTED_ROWS
    for part in parts:
        for t in C.TRAITS:
            assert abs(part[t].mean() - essays[t].mean()) <= 0.03, t


@needs_data
def test_committed_split_matches_seed(tmp_path):
    if not C.SPLITS_CSV.exists():
        pytest.skip("data/splits.csv not created yet")
    D.make_split(out=tmp_path / "re.csv")
    assert (tmp_path / "re.csv").read_bytes() == C.SPLITS_CSV.read_bytes()
