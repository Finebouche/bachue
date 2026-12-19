"""
Forecasting tasks of the benchmarks of reservoir computing (articles 3 and 4: the rules of the readout and its
expansions on tasks other than the canary songs), BACHUE_DATASET one of bachue.settings.FORECASTING_TASKS:
  - "NARMA10": the input u(t) drawn uniformly in [0, 0.5], the target the next value y(t + 1) of the NARMA system of order
    10, y(t + 1) = 0.3 y(t) + 0.05 y(t) sum_{i=0}^{9} y(t - i) + 1.5 u(t - 9) u(t) + 0.1 (Atiya & Parlos 2000);
  - "MackeyGlass84": the Mackey-Glass series, dx/dt = 0.2 x(t - 17) / (1 + x(t - 17)^10) - 0.1 x(t) (x = 1.2 before
    the start), integrated by Runge-Kutta 4 with a step of 0.1 and sampled every time unit, the target the value 84
    steps ahead (Jaeger & Haas 2004);
  - "Lorenz63": the Lorenz system (sigma = 10, rho = 28, beta = 8 / 3, from (1, 1, 1)) integrated by Runge-Kutta 4
    with the step dt = 0.025 of Gauthier et al. (2021), the target the three coordinates one step ahead;
  - "Lorenz63H20": the same series, the target the three coordinates 20 steps ahead (0.5 time unit, about half the
    Lyapunov time 1 / 0.906 of the system): one step ahead is too easy (a linear readout of the states reaches a
    NRMSE of 1e-7).
The series are integrated here, not by reservoirpy.datasets: the same values on every machine (reservoirpy 0.4.2 and
0.4.3 give different Mackey-Glass and Lorenz series).
Each series is the same for all the studies and evaluations (NARMA10: its inputs drawn with the seed SEED): TRAIN steps, the
first WASHOUT of them not scored (the reservoir forgets its zero state), then TEST steps; inputs and targets are
standardized with the statistics of the train steps.

Rows of the readouts: the state of the reservoir at each step (the reservoir runs over the whole series from a zero
state, train then test: its state depends on the past inputs only) and the target of that step, cut into chunks of CHUNK
steps, the "songs" of the rules of the readout (the online rules visit them in a random order at each epoch,
bachue.models.readout_rules.training.trained). Cross-validation of the studies (bachue.hpo.learning_rules_study,
partial_order2_study): the scored train steps in N_FOLDS contiguous blocks, fold k fitted on the others and scored on
block k, the reservoirs of fold k drawn with the seed CV_SEED + k and their HAG learning on the chunks of the fitted
steps. Score: the NRMSE, the mean over the outputs of the root mean squared error divided by the standard deviation of
the target (1: the mean of the target), capped at MAX_NRMSE (diverging online rules); the studies maximize -NRMSE.

Usage: python -m bachue.tasks.forecasting   (the length and the standard deviation of each series, and the NRMSE of
the persistence and of the mean predictors)
"""
import numpy as np

from bachue.settings import DATASET, FORECASTING_TASKS, N_FOLDS

SEED = 20261215
TRAIN, TEST, WASHOUT = 10000, 2000, 500
CHUNK = 100  # (steps of a row group of the readouts, and of a HAG pretraining instance)
PRETRAIN = 50  # (chunks of the HAG learning: the first ones of the fitted steps)
MAX_NRMSE = 10.0
HORIZONS = {"NARMA10": 1, "MackeyGlass84": 84, "Lorenz63": 1, "Lorenz63H20": 20}
TRANSIENT = 2000  # (steps discarded at the start of the generated series)


def narma10(n, rng):
    """(u, y) of the NARMA system of order 10, n steps (y(t) computed from the inputs up to t - 1)."""
    u = rng.uniform(0, 0.5, n)
    y = np.zeros(n)
    for t in range(9, n - 1):
        y[t + 1] = 0.3 * y[t] + 0.05 * y[t] * y[t - 9:t + 1].sum() + 1.5 * u[t - 9] * u[t] + 0.1
    return u, y


def mackey_glass(n, tau=17, step=0.1):
    """n values of the Mackey-Glass series sampled every time unit (Runge-Kutta 4 with the step step, the delayed value
    at a half step the mean of its two neighbours)."""
    delay, per_unit = int(round(tau / step)), int(round(1 / step))
    x = np.full(delay + 1 + n * per_unit, 1.2)

    def f(current, delayed):  # (the power by products: pow differs between the mathematical libraries, and the
        # series is chaotic)
        squared = delayed * delayed
        fourth = squared * squared
        return 0.2 * delayed / (1 + fourth * fourth * squared) - 0.1 * current
    for i in range(delay, len(x) - 1):
        d0, d1 = x[i - delay], x[i - delay + 1]
        dm = 0.5 * (d0 + d1)
        k1 = f(x[i], d0)
        k2 = f(x[i] + 0.5 * step * k1, dm)
        k3 = f(x[i] + 0.5 * step * k2, dm)
        k4 = f(x[i] + step * k3, d1)
        x[i + 1] = x[i] + step / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x[delay + per_unit::per_unit][:n, None]


def lorenz(n, dt=0.025):
    """n states (x, y, z) of the Lorenz system from (1, 1, 1), Runge-Kutta 4 with the step dt."""
    def f(s):
        return np.array([10 * (s[1] - s[0]), s[0] * (28 - s[2]) - s[1], s[0] * s[1] - 8 / 3 * s[2]])
    states = np.empty((n, 3))
    s = np.ones(3)
    for i in range(n):
        k1 = f(s)
        k2 = f(s + 0.5 * dt * k1)
        k3 = f(s + 0.5 * dt * k2)
        k4 = f(s + dt * k3)
        s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        states[i] = s
    return states


def series(name=DATASET):
    """(inputs (TRAIN + TEST, d), targets (TRAIN + TEST, k)) of a task, not standardized."""
    n, horizon = TRAIN + TEST, HORIZONS[name]
    if name == "NARMA10":
        u, y = narma10(TRANSIENT + n + horizon, np.random.default_rng(SEED))
        return u[TRANSIENT:TRANSIENT + n, None], y[TRANSIENT + horizon:TRANSIENT + n + horizon, None]
    if name == "MackeyGlass84":
        x = mackey_glass(TRANSIENT + n + horizon)
    elif name in ("Lorenz63", "Lorenz63H20"):
        x = lorenz(TRANSIENT + n + horizon)
    else:
        raise ValueError(f"{name}: one of {FORECASTING_TASKS}")
    return x[TRANSIENT:TRANSIENT + n], x[TRANSIENT + horizon:TRANSIENT + n + horizon]


def task_data(name=DATASET):
    """dict(inputs, targets: standardized with the train steps, (TRAIN + TEST, d) and (TRAIN + TEST, k); name) of a
    task."""
    u, y = series(name)
    u = (u - u[:TRAIN].mean(axis=0)) / u[:TRAIN].std(axis=0)
    y = (y - y[:TRAIN].mean(axis=0)) / y[:TRAIN].std(axis=0)
    return dict(name=name, inputs=u.astype(np.float32), targets=y)


def chunks(start, stop):
    """[(start, stop)] of the chunks of CHUNK steps between start and stop (the last one shorter)."""
    return [(int(a), int(min(a + CHUNK, stop))) for a in range(int(start), int(stop), CHUNK)]


def folds():
    """[(fitted chunks, validation chunks)] of the N_FOLDS contiguous blocks of the scored train steps."""
    bounds = np.linspace(WASHOUT, TRAIN, N_FOLDS + 1).round().astype(int)
    blocks = [chunks(bounds[k], bounds[k + 1]) for k in range(N_FOLDS)]
    return [([c for j, block in enumerate(blocks) if j != k for c in block], blocks[k]) for k in range(N_FOLDS)]


def pretrain_of(data, fitted):
    """HAG pretraining instances: the inputs of the first PRETRAIN chunks of the fitted steps."""
    return np.array([data["inputs"][a:b] for a, b in fitted[:PRETRAIN]], dtype=object)


def rows_of(states, data, keys):
    """({start: (states, targets)}, {start: states}) of the chunks keys [(start, stop)], keyed by their first step (an
    integer: the "songs" of the rules)."""
    rows = {a: (np.asarray(states[a:b], dtype=np.float64), data["targets"][a:b]) for a, b in keys}
    return rows, {key: x for key, (x, _) in rows.items()}


def nrmse(outputs, targets):
    """Mean over the outputs of the root mean squared error divided by the standard deviation of the target, capped at
    MAX_NRMSE (non-finite outputs: MAX_NRMSE)."""
    outputs, targets = np.asarray(outputs, dtype=np.float64), np.asarray(targets, dtype=np.float64)
    with np.errstate(all="ignore"):
        error = np.sqrt(np.mean((outputs - targets) ** 2, axis=0)) / targets.std(axis=0)
    value = float(np.mean(error))
    return value if np.isfinite(value) and value < MAX_NRMSE else MAX_NRMSE


def score(outputs, targets):
    """-NRMSE of the outputs (the score maximized by the studies; a function of the module: picklable)."""
    return -nrmse(outputs, targets)


if __name__ == "__main__":
    for name in FORECASTING_TASKS:
        data = task_data(name)
        u, y = data["inputs"], data["targets"]
        test = slice(TRAIN, TRAIN + TEST)
        lag = HORIZONS[name]
        persistence = nrmse(y[TRAIN - lag:TRAIN + TEST - lag], y[test]) if u.shape[1] == y.shape[1] else float("nan")
        print(f"{name}: inputs {u.shape}, targets {y.shape}, test NRMSE of the mean {nrmse(np.zeros_like(y[test]), y[test]):.3f}, "
              f"of the persistence {persistence:.3f}")
