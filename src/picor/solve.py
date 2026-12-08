"""Solve y = K x for the true species amounts x.

Three solvers (`solve`):

substitution
    Forward substitution with optional clipping, as PICor 1.2.1. Needs K
    lower triangular in nominal-mass order, which holds without tracer
    purity (heavy isotopes only add mass). Default for such models.
exact
    numpy.linalg.solve: the exact solution of the square system, negative
    values included. Equals substitution without clipping when K is
    triangular. Works for any K, e.g. with tracer purity.
nnls
    Non-negative least squares (scipy.optimize.nnls), per sample: the x >= 0
    that fits the measurement best. Equals `exact` when that is non-negative.
    Unlike clipping inside the substitution, a channel set to 0 does not
    shift the remaining channels (clipping removes too little spill-over
    from heavier channels and biases them upwards).

Forward substitution: K is lower triangular in order of nominal mass, so x
follows from light to heavy:

    x_i = r_i / K[i, i],  then  r_j -= K[j, i] * x_i  for every heavier channel j

with r the measured values minus the spill-over already removed. All samples
(rows) are solved at once; one model serves any number of samples.

Clipping (PICor 1.2.1 and default): a residual r_j that becomes negative after
a subtraction is set to 0. Measured data are noisy, and a negative amount has
no meaning, but clipping biases small channels upwards. With `clip=False` the
exact solution is returned, negative values included.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.optimize import nnls as _nnls

SOLVERS = ("substitution", "exact", "nnls")


def solve(
    matrix: np.ndarray,
    values: np.ndarray,
    order: Sequence[int],
    nominal_shift: np.ndarray,
    solver: str,
    clip: bool = True,
) -> np.ndarray:
    """x for measured values (samples x labels) with the named solver.

    `clip` only applies to `substitution`.
    """
    if solver == "substitution":
        return forward_substitution(matrix, values, order, nominal_shift, clip=clip)
    data = _check_shape(matrix, values)
    if solver == "exact":
        return np.linalg.solve(matrix, data.T).T
    if solver == "nnls":
        out = np.empty_like(data)
        for row in range(data.shape[0]):
            out[row], _ = _nnls(matrix, data[row])
        return out
    raise ValueError(f"Unknown solver {solver!r}; use one of {SOLVERS}")


def _check_shape(matrix, values):
    data = np.array(values, dtype=np.float64, copy=True)
    n = matrix.shape[0]
    if data.ndim != 2 or data.shape[1] != n:
        raise ValueError(f"values must have shape (samples, {n}), got {data.shape}")
    return data


def forward_substitution(
    matrix: np.ndarray,
    values: np.ndarray,
    order: Sequence[int],
    nominal_shift: np.ndarray,
    clip: bool = True,
) -> np.ndarray:
    """Return x for measured values (samples x labels); see the module docstring.

    Only channels of strictly higher nominal mass receive spill-over; labels
    of equal nominal mass do not exchange any (their overlap is reported by
    the model, not corrected).
    """
    data = np.array(values, dtype=np.float64, copy=True)
    n = matrix.shape[0]
    if data.ndim != 2 or data.shape[1] != n:
        raise ValueError(f"values must have shape (samples, {n}), got {data.shape}")
    for position, i in enumerate(order):
        data[:, i] = data[:, i] / matrix[i, i]
        for j in order[position + 1 :]:
            if nominal_shift[j] <= nominal_shift[i]:
                continue
            data[:, j] -= matrix[j, i] * data[:, i]
            if clip:
                np.maximum(data[:, j], 0, out=data[:, j], where=~np.isnan(data[:, j]))
    return data
