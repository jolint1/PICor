"""Mass resolution: which compositions are measured together.

With `correct_overlaps`, a channel collects every composition whose exact mass
lies within `min_mass_difference` of the composition the channel is named
after. `gain_distribution` lists, for the free atoms of one species, every set
of heavy isotopes up to a nominal mass shift with its exact mass gain and its
probability (`picor.model.gain_probability`, enumerated element by element).

PICor 1.2.1 enumerated all (d + 1)^k count vectors for a shift d and k heavy
isotopes and ignored shifts of 5 and more (`legacy.INDIRECT_OVERLAP_CUTOFF`).
Here there is no shift limit: sets with probability below `PRUNE_BELOW` are
dropped as they are built, and the dropped probability is bounded and
returned, so the cost stays small.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from math import comb

from picor.isotopes import IsotopeTable

# A peak counts as resolved from another at this many FWHM (Orbitrap model).
RESOLVED_FWHM_FACTOR = 1.66
# Heavy-isotope sets less probable than this are dropped. Their total is
# bounded by `GainDistribution.dropped` (far below float precision of the
# corrected values in practice; checked in the tests).
PRUNE_BELOW = 1e-20

Gain = tuple[int, float, float]  # (nominal shift, exact mass gain, probability)


def min_mass_difference(
    mass: float, charge: int, resolution: float, mz_calibration: float
) -> float:
    """Smallest mass difference (Da) at which two peaks count as resolved.

    Orbitrap: FWHM at m/z = (m/z)^1.5 / (R * sqrt(m/z of calibration)), with R
    the resolution at the calibration m/z. The window is 1.66 FWHM, in mass
    units (times |charge|).
    """
    if charge == 0:
        raise ValueError("Charge cannot be 0 with overlap correction")
    mz = abs(mass / charge)
    if mz_calibration <= 0 or mz <= 0 or resolution <= 0:
        raise ValueError("mass, resolution and mz_calibration must be positive")
    fwhm = mz**1.5 / (resolution * mz_calibration**0.5)
    return RESOLVED_FWHM_FACTOR * abs(charge) * fwhm


def gain_distribution(
    free: Mapping[str, int], isotopes: IsotopeTable, max_shift: int
) -> dict[int, list[tuple[float, float]]]:
    """Heavy-isotope sets of the free atoms, by nominal shift (0..max_shift).

    Returns {shift: [(exact mass gain, probability), ...]}. The probabilities
    are those of `picor.model.gain_probability` (all other free atoms light).
    """
    return _gain_distribution(tuple(sorted(free.items())), isotopes, max_shift)[0]


def dropped_probability(
    free: Mapping[str, int], isotopes: IsotopeTable, max_shift: int
) -> float:
    """Upper bound on the probability left out by `gain_distribution`."""
    return _gain_distribution(tuple(sorted(free.items())), isotopes, max_shift)[1]


@lru_cache(maxsize=1024)
def _gain_distribution(free_items, isotopes, max_shift):
    combined: list[Gain] = [(0, 0.0, 1.0)]
    dropped = 0.0
    for element, n in free_items:
        entries, element_dropped = _element_gains(element, n, isotopes, max_shift)
        # A set containing a dropped entry has at most that entry's probability,
        # and all such sets together at most the dropped entries' sum.
        dropped += element_dropped
        merged: list[Gain] = []
        for shift1, mass1, prob1 in combined:
            for shift2, mass2, prob2 in entries:
                shift = shift1 + shift2
                if shift > max_shift:
                    continue
                prob = prob1 * prob2
                if prob < PRUNE_BELOW:
                    # All extensions of this partial set together have at most
                    # this probability (the remaining sets sum to <= 1).
                    dropped += prob
                    continue
                merged.append((shift, mass1 + mass2, prob))
        combined = merged
    by_shift: dict[int, list[tuple[float, float]]] = {}
    for shift, mass, prob in combined:
        by_shift.setdefault(shift, []).append((mass, prob))
    return by_shift, dropped


@lru_cache(maxsize=1024)
def _element_gains(element, n, isotopes, max_shift):
    """Heavy-isotope sets of n free atoms of one element: [(shift, mass, prob)]."""
    light = isotopes.lightest[element]
    heavy = isotopes.heavy_isotopes(element)
    a_light = float(isotopes.abundance[light])
    m_light = float(isotopes.mass[light])
    entries: list[Gain] = []
    dropped = 0.0

    def walk(index, remaining, shift, mass, prob):
        # `prob` bounds the summed probability of every set below this branch:
        # the factors still to come sum to (a_rest + a_light)^remaining <= 1.
        nonlocal dropped
        if prob < PRUNE_BELOW:
            dropped += prob
            return
        if index == len(heavy):
            prob *= a_light**remaining
            if prob < PRUNE_BELOW:
                dropped += prob
            else:
                entries.append((shift, mass, prob))
            return
        isotope = heavy[index]
        step = isotopes.shift[isotope]
        a = float(isotopes.abundance[isotope])
        dm = float(isotopes.mass[isotope]) - m_light
        for k in range(remaining + 1):
            if shift + k * step > max_shift:
                break
            if k > 0 and a == 0.0:
                break  # abundance 0: exactly no sets with this isotope
            p = prob * comb(remaining, k) * a**k
            walk(index + 1, remaining - k, shift + k * step, mass + k * dm, p)

    walk(0, n, 0, 0.0, 1.0)
    return entries, dropped
