import numpy as np
import pytest

from tsmr import metrics

sk = pytest.importorskip("sklearn.metrics", reason="scikit-learn solo se usa para contrastar")


@pytest.fixture()
def data():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 200)
    scores = np.clip(y * 0.4 + rng.normal(0.3, 0.3, 200), 0, 1)
    scores = np.round(scores, 2)  # fuerza empates para probar su manejo
    return y, scores


def test_confusion_matrix_matches_sklearn(data):
    y, s = data
    pred = (s >= 0.5).astype(int)
    assert (metrics.confusion_matrix(y, pred, 2) == sk.confusion_matrix(y, pred, labels=[0, 1])).all()


def test_report_matches_sklearn(data):
    y, s = data
    pred = (s >= 0.5).astype(int)
    rep = metrics.classification_report(metrics.confusion_matrix(y, pred, 2), ["neg", "pos"])
    p, r, f, sup = sk.precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    for i, name in enumerate(["neg", "pos"]):
        assert rep["per_class"][name]["precision"] == pytest.approx(p[i])
        assert rep["per_class"][name]["recall"] == pytest.approx(r[i])
        assert rep["per_class"][name]["f1"] == pytest.approx(f[i])
        assert rep["per_class"][name]["support"] == sup[i]
    assert rep["accuracy"] == pytest.approx(sk.accuracy_score(y, pred))
    assert rep["macro_avg"]["f1"] == pytest.approx(f.mean())
    assert rep["weighted_avg"]["f1"] == pytest.approx(np.average(f, weights=sup))


def test_roc_auc_matches_sklearn_with_ties(data):
    y, s = data
    assert metrics.roc_auc(y, s) == pytest.approx(sk.roc_auc_score(y, s))
    fpr, tpr, _ = metrics.roc_curve(y, s)
    sf, st, _ = sk.roc_curve(y, s, drop_intermediate=False)
    assert metrics.auc(fpr, tpr) == pytest.approx(sk.auc(sf, st))


def test_roc_needs_both_classes():
    with pytest.raises(ValueError):
        metrics.roc_auc([1, 1, 1], [0.2, 0.5, 0.9])


def test_perfect_and_inverted_auc():
    assert metrics.roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert metrics.roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == pytest.approx(0.0)


def test_wilson_known_values():
    lo, hi = metrics.wilson_interval(41, 44)
    assert (lo, hi) == pytest.approx((0.8177, 0.9765), abs=1e-3)
    lo, hi = metrics.wilson_interval(44, 44)
    assert (lo, hi) == pytest.approx((0.9197, 1.0), abs=1e-3)
    assert metrics.wilson_interval(0, 0) == (0.0, 0.0)


def test_summarize_shape(data):
    y, s = data
    probs = np.column_stack([1 - s, s])
    out = metrics.summarize(y, probs, ["Derecha", "Izquierda"], "Izquierda")
    assert out["n"] == 200 and out["errors"] == 200 - np.trace(np.array(out["confusion_matrix"]))
    assert out["auc"] == pytest.approx(sk.roc_auc_score(y, s))
