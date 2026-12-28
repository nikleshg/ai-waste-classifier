import numpy as np
import pytest

from wastenet import metrics


def test_wilson_interval_brackets_the_proportion():
    low, high = metrics.wilson_interval(90, 100)
    assert low == pytest.approx(0.8256, abs=1e-3)
    assert high == pytest.approx(0.9448, abs=1e-3)
    assert metrics.wilson_interval(0, 0) == (0.0, 0.0)


def test_summary_counts_accuracy_and_confident_subset():
    labels = np.array([0, 1, 2, 3])
    probs = np.full((4, 6), 0.02)
    for row, (pred, p) in enumerate([(0, 0.9), (1, 0.9), (2, 0.5), (0, 0.5)]):
        probs[row] = (1 - p) / 5
        probs[row, pred] = p
    report = metrics.summarize(labels, probs)
    assert report["accuracy"] == 0.75
    assert report["confident"]["coverage"] == 0.5
    assert report["confident"]["accuracy"] == 1.0
    assert np.sum(report["confusion"]) == 4
