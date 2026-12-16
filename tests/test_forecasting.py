import numpy as np

from bachue.performances.forecasting_baselines import ngrc_features, ridge_predictions
from bachue.tasks.forecasting import MAX_NRMSE, TEST, TRAIN, WASHOUT, folds, narma10, nrmse, series, task_data


def test_series_reproducible_and_aligned():
    # the same series at each call; the target of NARMA10 its next value, of Mackey-Glass the value 84 steps ahead
    u, y = series("NARMA10")
    assert np.array_equal(u, series("NARMA10")[0]) and u.shape == y.shape == (TRAIN + TEST, 1)
    v, z = narma10(50, np.random.default_rng(0))
    t = 20
    assert np.isclose(z[t + 1], 0.3 * z[t] + 0.05 * z[t] * z[t - 9:t + 1].sum() + 1.5 * v[t - 9] * v[t] + 0.1)
    x, target = series("MackeyGlass84")
    assert np.allclose(x[84:], target[:-84])
    data = task_data("Lorenz63")
    assert data["inputs"].shape == (TRAIN + TEST, 3) and np.allclose(data["targets"][:TRAIN].std(axis=0), 1)


def test_folds_cover_the_scored_steps():
    # contiguous blocks covering the train steps after the washout, each fitted on the others
    blocks = [val for _, val in folds()]
    steps = np.concatenate([np.arange(a, b) for block in blocks for a, b in block])
    assert np.array_equal(steps, np.arange(WASHOUT, TRAIN))
    for fit, val in folds():
        assert not set(fit) & set(val)


def test_nrmse():
    rng = np.random.default_rng(0)
    y = rng.normal(size=(1000, 2))
    assert nrmse(y, y) == 0 and abs(nrmse(np.zeros_like(y), y - y.mean(axis=0)) - 1) < 1e-12
    assert nrmse(np.full_like(y, np.nan), y) == MAX_NRMSE


def test_ngrc_learns_a_quadratic_map():
    # the target a product of two delayed inputs: in the features of NG-RC, learned exactly
    rng = np.random.default_rng(0)
    u = rng.normal(size=(2000, 1))
    target = np.vstack([[0.0], u[1:] * u[:-1]])
    F = ngrc_features(u, 2, 1)
    assert F.shape == (2000, 1 + 2 + 3)
    _, outputs = next(ridge_predictions(F[:1500], target[:1500], F[1500:], [1e-9]))
    assert nrmse(outputs, target[1500:]) < 1e-6
