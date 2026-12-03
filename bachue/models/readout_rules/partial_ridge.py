"""
Partial ridge readout, as a reservoirpy node: a ridge regression whose penalty spares the first principal directions
of its inputs.

The ridge regression penalizes the weights along all the principal directions of the centered inputs X (n rows) with
the same coefficient. With the singular value decomposition X = sum_i s_i u_i v_i^T (s_1 >= s_2 >= ...), its weights
are W = sum_i v_i s_i / (s_i^2 + ridge) u_i^T Y. Here the coefficient is 0 along the k = `unpenalized` first directions
(the largest singular values: the directions of the largest variance of the inputs) and `ridge` along the others:

    W = argmin ||X W - Y||^2 + ridge ||(I - V_k V_k^T) W||^2,    V_k = [v_1 ... v_k]
      = sum_{i <= k} v_i u_i^T Y / s_i  +  sum_{i > k} v_i s_i / (s_i^2 + ridge) u_i^T Y

(Y centered; the bias is the unpenalized constant term.) unpenalized = 0: the ridge regression. unpenalized at least
the rank of X: the least squares solution of smallest norm (pseudo-inverse), whatever the ridge. A large ridge: the
regression on the k first principal components alone. Along an unpenalized direction, a negligible singular value is
ignored (as np.linalg.pinv: no division by 0).

The decomposition is kept: set_penalty solves the regression again for another ridge and another number of unpenalized
directions without computing it again (their choice by cross-validation). set_penalties solves it for any coefficients,
one for each principal direction: W = sum_i v_i s_i / (s_i^2 + ridge_i) u_i^T Y, the minimum of
||X W - Y||^2 + sum_i ridge_i (v_i^T W)^2 (bachue.models.readout_rules.uniform_ridge draws them).

Example (states of a reservoir, one-hot targets):
    >>> readout = PartialRidge(ridge=1e-4, unpenalized=16).fit(states, targets)
    >>> scores = readout.run(test_states)
"""
from typing import Iterable, Optional

import numpy as np
from reservoirpy.node import ParallelNode


class PartialRidge(ParallelNode):
    """Ridge readout whose ``unpenalized`` first principal directions are not penalized (see the module docstring).

    Parameters
    ----------
    ridge : float, default to 0.0
        L2 regularization parameter of the weights along the other principal directions.
    unpenalized : int, default to 0
        Number of principal directions of the centered inputs, from the largest singular value, without penalty.
    input_dim, output_dim : int, optional
        Inferred at the first call.
    name : str, optional
    """

    def __init__(self, ridge: float = 0.0, unpenalized: int = 0, input_dim: Optional[int] = None,
                 output_dim: Optional[int] = None, name: Optional[str] = None):
        self.ridge = ridge
        self.unpenalized = unpenalized
        self.name = name
        self.state = {}
        self.input_dim = input_dim
        self.output_dim = output_dim

    def initialize(self, x, y=None):
        self._set_input_dim(x)
        self._set_output_dim(y)
        self.state = {"out": np.zeros((self.output_dim,))}
        self.initialized = True

    def _step(self, state, x):
        return {"out": np.asarray(x, dtype=np.float64) @ self.Wout + self.bias}

    def _run(self, state, x):
        out = np.asarray(x, dtype=np.float64) @ self.Wout + self.bias
        return {"out": out[-1]}, out

    def worker(self, x, y):
        return x, y

    def master(self, generator: Iterable):
        xs, ys = zip(*generator)
        X, Y = np.concatenate(xs).astype(np.float64), np.concatenate(ys).astype(np.float64)
        self.x_mean, self.y_mean = X.mean(axis=0), Y.mean(axis=0)
        left, self.singular_values, self.directions = np.linalg.svd(X - self.x_mean, full_matrices=False)
        self.projected = left.T @ (Y - self.y_mean)  # (u_i^T Y, one row per principal direction)
        self.set_penalty(self.ridge, self.unpenalized)

    def set_penalty(self, ridge: float, unpenalized: int) -> "PartialRidge":
        """Solves the trained regression again with this ridge coefficient and this number of unpenalized first
        principal directions (from its kept decomposition)."""
        self.ridge, self.unpenalized = ridge, unpenalized
        return self.set_penalties(np.where(np.arange(len(self.singular_values)) < unpenalized, 0.0, ridge))

    def set_penalties(self, penalties) -> "PartialRidge":
        """Solves the trained regression again with the ridge coefficient penalties[i] along the principal direction
        i (from the largest singular value)."""
        squares = self.singular_values ** 2
        denominator = squares + penalties
        tolerance = squares.max() * np.finfo(float).eps * len(squares)
        gains = np.divide(self.singular_values, denominator, out=np.zeros_like(denominator), where=denominator > tolerance)
        self.Wout = self.directions.T @ (gains[:, None] * self.projected)
        self.bias = self.y_mean - self.x_mean @ self.Wout
        return self
