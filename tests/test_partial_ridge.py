import numpy as np
import pytest
from reservoirpy.nodes import Ridge

from bachue.hpo.learning_rules_study import UNPENALIZED, configurations
from bachue.common import RIDGES
from bachue.models.readout_rules.partial_ridge import PartialRidge
from bachue.models.readout_rules.training import rule_inputs, trained


def data(rng, n=400, d=12):
    """Correlated inputs (singular values over 3 decades) with a mean, targets with a mean far from 0."""
    X = rng.normal(size=(n, d)) @ (rng.normal(size=(d, d)) * 10.0 ** np.linspace(0, -3, d)) + rng.normal(size=d)
    return X, X @ rng.normal(size=(d, 3)) + 5.0 + 0.1 * rng.normal(size=(n, 3))


@pytest.mark.parametrize("ridge", [1e-8, 1e-3, 1.0])
def test_without_unpenalized_direction_it_is_the_ridge_regression(ridge):
    rng = np.random.default_rng(0)
    X, Y = data(rng)
    reference = Ridge(ridge=ridge, solver="svd").fit(X, Y)
    readout = PartialRidge(ridge=ridge).fit(X, Y)
    X_test = rng.normal(size=(50, X.shape[1]))
    np.testing.assert_allclose(readout.run(X_test), reference.run(X_test), rtol=1e-8, atol=1e-8)
    assert readout.Wout.shape == (12, 3) and readout.bias.shape == (3,)


@pytest.mark.parametrize("shape", [(400, 12), (10, 30)])  # (more rows than inputs, then fewer: rank 9)
def test_all_the_directions_unpenalized_give_the_least_squares(shape):
    rng = np.random.default_rng(0)
    X, Y = data(rng, *shape)
    readout = PartialRidge(ridge=10.0, unpenalized=min(shape)).fit(X, Y)
    Xc, Yc = X - X.mean(axis=0), Y - Y.mean(axis=0)
    weights = np.linalg.pinv(Xc) @ Yc  # (the least squares solution of smallest norm)
    np.testing.assert_allclose(readout.Wout, weights, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(readout.bias, Y.mean(axis=0) - X.mean(axis=0) @ weights, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("unpenalized", [1, 4, 11])
def test_the_weights_minimize_the_partially_penalized_squares(unpenalized):
    rng = np.random.default_rng(1)
    X, Y = data(rng)
    ridge = 1e3  # (of the order of the squared singular values of the first directions: the penalty weighs on them)
    readout = PartialRidge(ridge=ridge, unpenalized=unpenalized).fit(X, Y)
    Xc, Yc = X - X.mean(axis=0), Y - Y.mean(axis=0)
    first = np.linalg.svd(Xc, full_matrices=False)[2][:unpenalized].T  # (V_k: the unpenalized directions)
    penalty = ridge * (np.eye(X.shape[1]) - first @ first.T)
    # (the normal equations of ||Xc W - Yc||^2 + ridge ||(I - V_k V_k^T) W||^2)
    np.testing.assert_allclose((Xc.T @ Xc + penalty) @ readout.Wout, Xc.T @ Yc, rtol=1e-7, atol=1e-7)
    # (and not those of the ridge regression: the penalty changes the weights)
    assert np.abs(readout.Wout - PartialRidge(ridge=ridge).fit(X, Y).Wout).max() > 1e-3


def test_a_large_ridge_keeps_the_first_principal_components_alone():
    rng = np.random.default_rng(2)
    X, Y = data(rng)
    readout = PartialRidge(ridge=1e12, unpenalized=3).fit(X, Y)
    Xc, Yc = X - X.mean(axis=0), Y - Y.mean(axis=0)
    first = np.linalg.svd(Xc, full_matrices=False)[2][:3].T
    components = first @ np.linalg.lstsq(Xc @ first, Yc, rcond=None)[0]  # (regression on 3 principal components)
    np.testing.assert_allclose(readout.Wout, components, rtol=1e-6, atol=1e-8)


def test_set_penalty_solves_again_as_a_new_fit():
    rng = np.random.default_rng(3)
    X, Y = data(rng)
    readout = PartialRidge(ridge=1.0, unpenalized=2).fit(X, Y)
    again = readout.set_penalty(1e-4, 7).Wout.copy()
    np.testing.assert_allclose(again, PartialRidge(ridge=1e-4, unpenalized=7).fit(X, Y).Wout, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(readout.run(X), X @ readout.Wout + readout.bias)


def test_rule_of_the_studies():
    rng = np.random.default_rng(4)
    X, Y = data(rng)
    rows = {"a": (X[:200], Y[:200]), "b": (X[200:], Y[200:])}
    grid = configurations("partial_ridge")
    assert len(grid) == len(RIDGES) * len(UNPENALIZED) and all(epochs == [None] for _, epochs in grid)
    assert rule_inputs("partial_ridge") == ("partial_ridge", 1, None)
    with pytest.raises(ValueError):
        rule_inputs("partial_ridge:2")
    for hyper in (dict(ridge=1e-3, unpenalized=4), dict(ridge=1.0, unpenalized=1)):  # (one fit, solved twice)
        epochs, node = next(trained("partial_ridge", hyper, rows, ["a", "b"], rng, [None]))
        assert epochs is None
        expected = PartialRidge(**hyper).fit(X, Y)
        np.testing.assert_allclose(node.run(X), expected.run(X), rtol=1e-10, atol=1e-10)
