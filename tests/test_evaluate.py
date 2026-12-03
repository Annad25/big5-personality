"""Hand-checked metric values. See comments for the arithmetic."""
import numpy as np
import pandas as pd
import pytest

from src import config as C
from src import evaluate as E

# y_true = 1 1 1 1 0 0 0 0
# y_pred = 1 1 1 0 0 0 1 1
# correct: 5/8 -> accuracy 0.625
# class 1: TP=3 FP=2 FN=1 -> F1 = 6/(6+2+1) = 0.6667
# class 0: TP=2 FP=1 FN=2 -> F1 = 4/(4+1+2) = 0.5714 ; macro = 0.6190
YT = np.array([1, 1, 1, 1, 0, 0, 0, 0])
YP = np.array([1, 1, 1, 0, 0, 0, 1, 1])


def test_toy_metrics():
    m = E.trait_metrics(YT, YP)
    assert m["accuracy"] == pytest.approx(0.625)
    assert m["f1_pos"] == pytest.approx(2 / 3)
    assert m["macro_f1"] == pytest.approx((2 / 3 + 4 / 7) / 2)
    assert m["recall_pos"] == pytest.approx(0.75)
    assert m["recall_neg"] == pytest.approx(0.5)
    assert m["pred_pos_rate"] == pytest.approx(5 / 8)
    assert m["majority_acc"] == pytest.approx(0.5)


def test_matches_sklearn():
    from sklearn.metrics import f1_score

    rng = np.random.default_rng(0)
    yt, yp = rng.integers(0, 2, 200), rng.integers(0, 2, 200)
    assert E.trait_metrics(yt, yp)["macro_f1"] == pytest.approx(f1_score(yt, yp, average="macro"))


def test_mcnemar_toy():
    # A correct on 5 essays, B (perfect) on all 8: only_b_correct=3, only_a_correct=0
    # exact two-sided p = 2 * P(X <= 0 | n=3, p=.5) = 2/8 = 0.25
    r = E.mcnemar_test(YT, YP, YT)
    assert (r["only_a_correct"], r["only_b_correct"]) == (0, 3)
    assert r["pvalue"] == pytest.approx(0.25)


def test_perfect_and_inverted():
    assert E.trait_metrics(YT, YT)["accuracy"] == 1.0
    assert E.trait_metrics(YT, YT)["macro_f1"] == 1.0
    assert E.trait_metrics(YT, 1 - YT)["accuracy"] == 0.0
    assert E.trait_metrics(YT, 1 - YT)["macro_f1"] == 0.0


def test_invalid_counts_as_wrong():
    yp = YT.copy()
    yp[0] = C.INVALID
    m = E.trait_metrics(YT, yp)
    assert m["accuracy"] == pytest.approx(7 / 8)
    assert m["n_invalid"] == 1


def _preds(ids, flip=False):
    rows = []
    for i, a in enumerate(ids):
        for t in C.TRAITS:
            y = i % 2
            rows.append({"AUTHID": a, "trait": t, "y_true": y, "y_pred": 1 - y if flip else y, "score": np.nan})
    return pd.DataFrame(rows)


def test_missing_predictions_raise():
    ids = [f"id{i}" for i in range(10)]
    p = _preds(ids[:-1])
    with pytest.raises(ValueError, match="no EXT prediction"):
        E.check_coverage(p, ids)


def test_duplicate_predictions_raise():
    ids = [f"id{i}" for i in range(4)]
    p = pd.concat([_preds(ids), _preds(ids[:1])])
    with pytest.raises(ValueError, match="duplicated"):
        E.check_coverage(p, ids)


def test_bootstrap_ci_contains_point():
    rng = np.random.default_rng(1)
    yt = rng.integers(0, 2, 300)
    yp = np.where(rng.random(300) < 0.6, yt, 1 - yt)
    ci = E.bootstrap_ci(yt, yp)
    acc = (yt == yp).mean()
    assert ci["accuracy_ci"][0] <= acc <= ci["accuracy_ci"][1]
    assert ci == E.bootstrap_ci(yt, yp)  # seeded -> identical


def test_consistency():
    ids = [f"id{i}" for i in range(4)]
    a, b = _preds(ids), _preds(ids)
    b.loc[(b.AUTHID == "id0") & (b.trait == "EXT"), "y_pred"] = 1  # id0 EXT was 0
    c = E.consistency(a, b, ids)
    assert c["per_trait"]["EXT"]["agreement"] == pytest.approx(0.75)
    assert c["per_trait"]["NEU"]["agreement"] == 1.0
    assert c["all_five_exact_match"] == pytest.approx(0.75)


def test_view_rejects_label_mismatch():
    ids = [f"id{i}" for i in range(4)]
    a, b = _preds(ids), _preds(ids)
    b.loc[0, "y_true"] = 1 - b.loc[0, "y_true"]
    with pytest.raises(ValueError, match="y_true differs"):
        E.evaluate_view({"a": a, "b": b}, ids, n_boot=10)
