"""Solve y = K x for the true species amounts x.

K is lower triangular in order of nominal mass (heavy isotopes only add
mass), so x follows from light to heavy by forward substitution:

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
