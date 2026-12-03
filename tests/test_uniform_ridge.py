import numpy as np
import pytest
from reservoirpy.nodes import Ridge

from bachue.common import RIDGES
from bachue.hpo.learning_rules_study import LOW_DECADES, LOW_FRACTIONS, configurations
from bachue.models.readout_rules.training import rule_inputs, trained
from bachue.models.readout_rules.uniform_ridge import UniformRidge


def data(rng, n=400, d=12):
    """Correlated inputs (singular values over 3 decades) with a mean, targets with a mean far from 0."""
    X = rng.normal(size=(n, d)) @ (rng.normal(size=(d, d)) * 10.0 ** np.linspace(0, -3, d)) + rng.normal(size=d)
    return X, X @ rng.normal(size=(d, 3)) + 5.0 + 0.1 * rng.normal(size=(n, 3))


@pytest.mark.parametrize("law", ["uniform", "log_uniform"])
@pytest.mark.parametrize("ridge", [1e-8, 1e-3, 1.0])
def test_equal_bounds_give_the_ridge_regression(ridge, law):
    rng = np.random.default_rng(0)
    X, Y = data(rng)
    reference = Ridge(ridge=ridge, solver="svd").fit(X, Y)
    readout = UniformRidge(low=ridge, high=ridge, law=law).fit(X, Y)
    X_test = rng.normal(size=(50, X.shape[1]))
    np.testing.assert_allclose(readout.run(X_test), reference.run(X_test), rtol=1e-8, atol=1e-8)
    assert readout.Wout.shape == (12, 3) and readout.bias.shape == (3,)


def test_the_weights_minimize_the_squares_penalized_along_each_direction():
    rng = np.random.default_rng(1)
    X, Y = data(rng)
    low, high = 10.0, 1e3  # (of the order of the squared singular values of the first directions)
    readout = UniformRidge(low=low, high=high, seed=5).fit(X, Y)
    Xc, Yc = X - X.mean(axis=0), Y - Y.mean(axis=0)
    directions = np.linalg.svd(Xc, full_matrices=False)[2]  # (rows v_i)
    penalties = low + (high - low) * np.random.default_rng(5).uniform(size=len(directions))
    assert penalties.min() >= low and penalties.max() <= high and len(set(penalties)) == len(penalties)
    # (the normal equations of ||Xc W - Yc||^2 + sum_i ridge_i (v_i^T W)^2)
    penalty = directions.T @ (penalties[:, None] * directions)
    np.testing.assert_allclose((Xc.T @ Xc + penalty) @ readout.Wout, Xc.T @ Yc, rtol=1e-7, atol=1e-7)
    # (and not those of the ridge regression of the mean coefficient: the draws change the weights)
    assert np.abs(readout.Wout - UniformRidge(low=penalties.mean(), high=penalties.mean()).fit(X, Y).Wout).max() > 1e-3


def test_log_uniform_law():
    rng = np.random.default_rng(1)
    X, Y = data(rng)
    low, high = 1e-2, 1e4  # (6 decades, around the squared singular values)
    readout = UniformRidge(low=low, high=high, law="log_uniform", seed=5).fit(X, Y)
    Xc, Yc = X - X.mean(axis=0), Y - Y.mean(axis=0)
    directions = np.linalg.svd(Xc, full_matrices=False)[2]
    draws = np.random.default_rng(5).uniform(size=len(directions))
    penalties = 10.0 ** (np.log10(low) + 6 * draws)  # (log10 of the coefficients uniform between -2 and 4)
    penalty = directions.T @ (penalties[:, None] * directions)
    np.testing.assert_allclose((Xc.T @ Xc + penalty) @ readout.Wout, Xc.T @ Yc, rtol=1e-7, atol=1e-7)
    # (the same draws as the uniform law, other coefficients: other weights)
    uniform = UniformRidge(low=low, high=high, seed=5).fit(X, Y)
    np.testing.assert_array_equal(uniform.draws, readout.draws)
    assert np.abs(readout.Wout - uniform.Wout).max() > 1e-3
    with pytest.raises(ValueError):
        readout.set_bounds(0.0, 1.0, "log_uniform")
    with pytest.raises(ValueError):
        readout.set_bounds(1.0, 2.0, "normal")


def test_the_draws_depend_on_the_seed_alone():
    rng = np.random.default_rng(2)
    X, Y = data(rng)
    first = UniformRidge(low=1.0, high=1e3, seed=0).fit(X, Y)
    np.testing.assert_array_equal(first.draws, UniformRidge(low=0.0, high=1.0, seed=0).fit(X[:100], Y[:100]).draws)
    assert np.abs(first.Wout - UniformRidge(low=1.0, high=1e3, seed=1).fit(X, Y).Wout).max() > 1e-3


def test_set_bounds_solves_again_as_a_new_fit():
    rng = np.random.default_rng(3)
    X, Y = data(rng, 10, 30)  # (fewer rows than inputs: 10 principal directions)
    readout = UniformRidge(low=1.0, high=2.0).fit(X, Y)
    assert len(readout.draws) == 10
    again = readout.set_bounds(1e-4, 1e-2).Wout.copy()
    np.testing.assert_allclose(again, UniformRidge(low=1e-4, high=1e-2).fit(X, Y).Wout, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(readout.run(X), X @ readout.Wout + readout.bias)


def test_rule_of_the_studies():
    rng = np.random.default_rng(4)
    X, Y = data(rng)
    rows = {"a": (X[:200], Y[:200]), "b": (X[200:], Y[200:])}
    grid = configurations("uniform_ridge")
    assert len(grid) == len(RIDGES) * (len(LOW_FRACTIONS) + len(LOW_DECADES)) and all(epochs == [None] for _, epochs in grid)
    assert all(hyper["ridge_low"] < hyper["ridge_high"] for hyper, _ in grid)  # (never the ridge regression)
    assert all(hyper["ridge_low"] > 0 for hyper, _ in grid if hyper["law"] == "log_uniform")
    assert {hyper["law"] for hyper, _ in grid} == {"uniform", "log_uniform"}
    assert rule_inputs("uniform_ridge") == ("uniform_ridge", 1, None)
    with pytest.raises(ValueError):
        rule_inputs("uniform_ridge:2")
    for hyper in (dict(law="uniform", ridge_low=0.0, ridge_high=1e-3), dict(law="log_uniform", ridge_low=1e-4, ridge_high=1.0)):  # (one fit, solved twice)
        epochs, node = next(trained("uniform_ridge", hyper, rows, ["a", "b"], rng, [None]))
        assert epochs is None
        expected = UniformRidge(low=hyper["ridge_low"], high=hyper["ridge_high"], law=hyper["law"]).fit(X, Y)
        np.testing.assert_allclose(node.run(X), expected.run(X), rtol=1e-10, atol=1e-10)
