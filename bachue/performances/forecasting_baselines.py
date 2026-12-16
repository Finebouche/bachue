"""
References without reservoir on the forecasting tasks (bachue.tasks.forecasting, BACHUE_DATASET one of
bachue.settings.FORECASTING_TASKS), for article 4: two readouts on the past inputs themselves, their hyperparameters
chosen on a grid by the cross-validation of the studies (the N_FOLDS contiguous blocks of the scored train steps, the
mean NRMSE of the folds), then trained on the scored train steps and scored on the test steps (deterministic: no seed).
  - "ngrc": the next-generation reservoir computer of Gauthier et al. (2021), a ridge readout on a constant, the
    inputs at the K delays 0, S, ..., (K - 1) S and all their products of degree 2 (the unique monomials); K in
    NGRC_DELAYS, S in NGRC_STRIDES, the ridge coefficient in RIDGES;
  - "volterra": the ridge readout on the Volterra kernel of Gonon, Grigoryeva & Ortega (2022)
    (bachue.models.volterra_kernel) of the last VOLTERRA_WINDOW inputs, in dual form (bachue.models.readout_rules.kernel_ridge);
    theta in VOLTERRA_THETAS and the memory 1 - mu in VOLTERRA_MEMORIES (lambda = mu sqrt(1 - theta^2)), the ridge
    coefficient in KERNEL_RIDGES.
Results (one row each: the chosen hyperparameters, cv_nrmse, nrmse) in the database of the evaluations of the dataset,
outputs/expansions/performances/<dataset>_db.sqlite3 (bachue.analysis.evaluations): <dataset>_ngrc_<K S> (size: the
span K S of the delays) and <dataset>_volterra_<window>; their curves: the NRMSE of the cross-validation of each point
of the grid.
Usage: BACHUE_DATASET=<task> python -m bachue.performances.forecasting_baselines ngrc|volterra
"""
import sys
from itertools import product

import numpy as np
import pandas as pd

from bachue.analysis import evaluations
from bachue.common import OUTPUTS_DIR
from bachue.hpo.kernel_study import KERNEL_RIDGES
from bachue.models.readout_rules.kernel_ridge import KernelRidge
from bachue.models.volterra_kernel import clipped, lagged_points, max_norm, parameters, volterra_gram
from bachue.settings import DATASET, DATASET_NAME, TASK
from bachue.tasks.forecasting import TEST, TRAIN, WASHOUT, folds, nrmse, task_data

RIDGES = 10.0 ** np.arange(-10, 4)
NGRC_DELAYS = [1, 2, 3, 4, 6, 8, 10, 12, 16, 20]
NGRC_STRIDES = [1, 2, 5, 10, 17, 25]
VOLTERRA_WINDOW = 100
VOLTERRA_THETAS = [0.1, 0.3, 0.5, 0.7, 0.9]
VOLTERRA_MEMORIES = [0.3, 0.1, 0.03, 0.01, 0.003, 0.001]
OUTPUTS = OUTPUTS_DIR / "expansions" / "performances" / DATASET_NAME  # (the CSV of other results, none here)


def ngrc_features(inputs, delays, stride):
    """(T, 1 + p + p (p + 1) / 2) features of NG-RC at each step: a constant, the p = d * delays inputs at the delays
    0, stride, ..., (delays - 1) stride (zero before the start), and their products of degree 2."""
    T = len(inputs)
    linear = np.hstack([np.vstack([np.zeros((j * stride, inputs.shape[1])), inputs[:T - j * stride]])
                        for j in range(delays)])
    a, b = np.triu_indices(linear.shape[1])
    return np.hstack([np.ones((T, 1)), linear, linear[:, a] * linear[:, b]])


def ridge_predictions(F_fit, Y_fit, F_val, ridges):
    """[(ridge, outputs on F_val)] of the ridge readouts on the features (the constant column not penalized: the
    features centered with the fitted rows)."""
    mean_f, mean_y = F_fit[:, 1:].mean(axis=0), Y_fit.mean(axis=0)
    A, C = F_fit[:, 1:] - mean_f, F_val[:, 1:] - mean_f
    values, vectors = np.linalg.eigh(A.T @ A)
    projected = vectors.T @ (A.T @ (Y_fit - mean_y))
    for ridge in ridges:
        W = vectors @ (projected / (values + ridge)[:, None])
        yield ridge, C @ W + mean_y


def scored_steps(blocks):
    """Indices of the steps of chunks [(start, stop)]."""
    return np.concatenate([np.arange(a, b) for a, b in blocks])


def ngrc(data):
    """(row of the result, curves) of NG-RC."""
    u, y = data["inputs"].astype(np.float64), data["targets"]
    curves = []
    for delays, stride in product(NGRC_DELAYS, NGRC_STRIDES):
        if (delays - 1) * stride >= WASHOUT or (delays == 1 and stride > 1):
            continue
        F = ngrc_features(u, delays, stride)
        scores = dict.fromkeys(RIDGES, 0.0)
        for fit_chunks, val_chunks in folds():
            fit, val = scored_steps(fit_chunks), scored_steps(val_chunks)
            for ridge, outputs in ridge_predictions(F[fit], y[fit], F[val], RIDGES):
                scores[ridge] += nrmse(outputs, y[val]) / len(folds())
        curves += [dict(delays=delays, stride=stride, ridge=float(r), cv_nrmse=s) for r, s in scores.items()]
    curves = pd.DataFrame(curves)
    best = curves.loc[curves.cv_nrmse.idxmin()]
    delays, stride, ridge = int(best.delays), int(best.stride), float(best.ridge)
    F, train, test = ngrc_features(u, delays, stride), np.arange(WASHOUT, TRAIN), np.arange(TRAIN, TRAIN + TEST)
    _, outputs = next(ridge_predictions(F[train], y[train], F[test], [ridge]))
    row = dict(dataset=DATASET, kernel="ngrc", window=delays * stride, delays=delays, stride=stride, ridge=ridge,
               n_features=F.shape[1] - 1, cv_nrmse=float(best.cv_nrmse), nrmse=nrmse(outputs, y[test]))
    return row, curves


def volterra(data):
    """(row of the result, curves) of the Volterra kernel."""
    u, y = data["inputs"].astype(np.float64), data["targets"]
    train, test = np.arange(WASHOUT, TRAIN), np.arange(TRAIN, TRAIN + TEST)
    H = lagged_points(u, train, VOLTERRA_WINDOW)
    norm = max_norm(H)
    H_test = clipped(lagged_points(u, test, VOLTERRA_WINDOW), norm)
    position = {step: i for i, step in enumerate(train)}
    blocks = [([position[s] for s in scored_steps(f)], [position[s] for s in scored_steps(v)]) for f, v in folds()]
    curves = []
    for theta, memory in product(VOLTERRA_THETAS, VOLTERRA_MEMORIES):
        tau, lam = parameters(theta, 1 - memory, norm)
        K = volterra_gram(H, H, tau, lam)
        scores = dict.fromkeys(KERNEL_RIDGES, 0.0)
        for fit, val in blocks:
            readout = KernelRidge(K[np.ix_(fit, fit)], y[train][fit])
            for ridge, outputs in readout.predictions(K[np.ix_(val, fit)], KERNEL_RIDGES):
                scores[ridge] += nrmse(outputs, y[train][val]) / len(blocks)
        curves += [dict(theta=theta, memory=memory, ridge=float(r), cv_nrmse=s) for r, s in scores.items()]
        print(f"  theta {theta}, memory {memory}: best cross-validation NRMSE {min(scores.values()):.4f}", flush=True)
    curves = pd.DataFrame(curves)
    best = curves.loc[curves.cv_nrmse.idxmin()]
    tau, lam = parameters(float(best.theta), 1 - float(best.memory), norm)
    outputs = KernelRidge(volterra_gram(H, H, tau, lam), y[train]).predict(volterra_gram(H_test, H, tau, lam), float(best.ridge))
    row = dict(dataset=DATASET, kernel="volterra", window=VOLTERRA_WINDOW, theta=float(best.theta),
               memory=float(best.memory), tau=tau, lam=lam, ridge=float(best.ridge), cv_nrmse=float(best.cv_nrmse),
               nrmse=nrmse(outputs, y[test]))
    return row, curves


if __name__ == "__main__":
    if TASK != "forecasting":
        raise ValueError("BACHUE_DATASET: a forecasting task (bachue.settings.FORECASTING_TASKS)")
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command not in ("ngrc", "volterra"):
        raise ValueError(f"Unknown command {command!r}: ngrc or volterra")
    row, curves = (ngrc if command == "ngrc" else volterra)(task_data())
    print(row)
    evaluations.write("expansions", f"{DATASET_NAME}_{command}_{row['window']}", pd.DataFrame([row]),
                      curves.assign(condition="none", network_size=row["window"]), OUTPUTS)
