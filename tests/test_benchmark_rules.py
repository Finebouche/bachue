import numpy as np
import pytest

import bachue.datasets.benchmarks as benchmarks
from bachue.performances.hag_benchmarks_evaluation import seed_scores
from test_monomial_selection import data, moments


def instances(rng, n=900):
    """({instance: (state (1, N), one-hot label (1, 4))}, {instance: state}, labels): one row per instance, the
    classes given by the sign of x_0 x_1 and of x_2."""
    X, Y, _, labels = data(rng, n=n, songs=n // 30)
    return {i: (X[i:i + 1], Y[i:i + 1]) for i in range(n)}, {i: X[i:i + 1] for i in range(n)}, labels


@pytest.mark.parametrize("rule, hyper", [("ridge", dict(ridge=1.0, epochs=None)),
                                         ("nlms", dict(normalization="standardize", rate=0.3, epochs=30)),
                                         ("rls", dict(normalization="standardize", alpha=1e-2, epochs=1))])
def test_rules_on_instances(rule, hyper):
    # the rule on the states alone stays near 0.5; with the product which gives the classes, it learns them
    rng = np.random.default_rng(0)
    train_rows, train_states, _ = instances(rng)
    _, test_states, true = instances(rng, n=300)
    linear = seed_scores(rule, hyper, train_rows, train_states, test_states, None, true, 0)
    selected = {key: value for key, value in hyper.items() if key != "normalization"}
    product = seed_scores(f"{rule}:residual:1", selected, train_rows, train_states, test_states, None, true, 0)
    assert linear["accuracy"] < 0.6 < product["accuracy"] and 0 <= product["f1_macro"] <= 1


def test_pca_frames_on_instances():
    # all the principal components of the frames: all the products, among which x_0 x_1, which gives the classes
    rng = np.random.default_rng(0)
    train_rows, train_states, _ = instances(rng)
    _, test_states, true = instances(rng, n=300)
    frames = moments(np.vstack([x for x, _ in train_rows.values()]))
    result = seed_scores("ridge:pca_frames:12", dict(ridge=1.0, epochs=None), train_rows, train_states, test_states,
                         frames, true, 0)
    assert result["accuracy"] > 0.6


def test_instance_data_moments(monkeypatch):
    # the moments of all the frames of the chosen instances, the rows their last states
    runs = [np.arange(6.0).reshape(3, 2), np.arange(4.0).reshape(2, 2) + 10, np.ones((4, 2))]
    monkeypatch.setattr(benchmarks, "states", lambda reservoirs, inputs: runs)
    states, rows, frames = benchmarks.instance_data(None, [0, 1, 2], np.eye(3), [0, 2])
    stacked = np.vstack([runs[0], runs[2]])
    assert frames[0] == 7 and np.allclose(frames[1], stacked.sum(axis=0)) and np.allclose(frames[2], stacked.T @ stacked)
    assert np.allclose(states[1], runs[1][-1:]) and np.allclose(rows[2][1], [[0, 0, 1]])
    assert benchmarks.instance_data(None, [0, 1, 2], np.eye(3))[2] is None
