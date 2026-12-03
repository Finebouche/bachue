"""
Uniform ridge readout, as a reservoirpy node: a ridge regression with its own coefficient along each principal
direction of its inputs, the coefficients drawn from a uniform or a log-uniform law.

The ridge regression penalizes the weights along all the principal directions of the centered inputs X with the same
coefficient. Here, with the singular value decomposition X = sum_i s_i u_i v_i^T, the direction i has its coefficient
ridge_i, drawn independently of the others and of its singular value between `low` and `high`:

    W = argmin ||X W - Y||^2 + sum_i ridge_i (v_i^T W)^2  =  sum_i v_i s_i / (s_i^2 + ridge_i) u_i^T Y
    law "uniform":      ridge_i = low + (high - low) draw_i
    law "log_uniform":  ridge_i = low (high / low)^draw_i     (log ridge_i uniform; low > 0)
    draw_i uniform in [0, 1)

(Y centered; the bias is the unpenalized constant term.) low = high: the ridge regression. The uniform law gives
coefficients of the order of `high` (9 out of 10 above high / 10 when low = 0); the log-uniform law spreads them evenly
over the decades between `low` and `high`. The draws depend on `seed` alone, the same for both laws, and are kept with
the decomposition (bachue.models.readout_rules.partial_ridge, which solves the regression for given coefficients):
set_bounds solves the regression again for other bounds and another law with the same draws, without computing the
decomposition again (their choice by cross-validation).

Example (states of a reservoir, one-hot targets):
    >>> readout = UniformRidge(low=1e-8, high=1e-4, law="log_uniform").fit(states, targets)
    >>> scores = readout.run(test_states)
"""
from typing import Iterable, Optional

import numpy as np

from bachue.models.readout_rules.partial_ridge import PartialRidge


class UniformRidge(PartialRidge):
    """Ridge readout whose coefficient along each principal direction is drawn between ``low`` and ``high`` (see the
    module docstring).

    Parameters
    ----------
    low, high : float, default to 0.0
        Bounds of the L2 regularization parameters of the principal directions.
    law : {"uniform", "log_uniform"}, default to "uniform"
        Law of these parameters between the bounds: uniform, or uniform in logarithm (``low`` > 0).
    seed : int, default to 0
        Seed of the draws (one for each principal direction, from the largest singular value).
    input_dim, output_dim : int, optional
        Inferred at the first call.
    name : str, optional
    """

    def __init__(self, low: float = 0.0, high: float = 0.0, law: str = "uniform", seed: int = 0,
                 input_dim: Optional[int] = None, output_dim: Optional[int] = None, name: Optional[str] = None):
        super().__init__(input_dim=input_dim, output_dim=output_dim, name=name)
        self.low, self.high, self.law, self.seed = low, high, law, seed

    def master(self, generator: Iterable):
        super().master(generator)  # (the decomposition of the centered inputs)
        self.draws = np.random.default_rng(self.seed).uniform(size=len(self.singular_values))
        self.set_bounds(self.low, self.high, self.law)

    def set_bounds(self, low: float, high: float, law: str = "uniform") -> "UniformRidge":
        """Solves the trained regression again with the coefficients of its draws between these bounds, with this
        law."""
        if law not in ("uniform", "log_uniform"):
            raise ValueError(f"Unknown law '{law}': must be 'uniform' or 'log_uniform'.")
        if law == "log_uniform" and not low > 0:
            raise ValueError(f"low={low}: the log-uniform law needs a positive lower bound.")
        self.low, self.high, self.law = low, high, law
        return self.set_penalties(low + (high - low) * self.draws if law == "uniform" else low * (high / low) ** self.draws)
