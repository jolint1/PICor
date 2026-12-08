"""The correction model: which fraction of each labelled species lands in each channel.

Terms
-----
species
    A molecule with a given tracer composition, e.g. '3C13' = three 13C atoms
    from the tracer, every other atom still free to be any isotope.
channel
    A measured column, named by the composition it is meant to measure. Its
    value is the intensity of that composition with every other atom at its
    lightest isotope (plus, with `correct_overlaps`, every composition close
    enough in mass to be measured together with it).
free atoms
    The atoms of a species that are not tracer-labelled: per element, its
    count in the formula minus the tracer atoms of that element.

The measured channels are y = K x, with x the true amount of each species and
K[j, i] the probability that species i is measured in channel j. Every entry
of K comes from one formula, `gain_probability`: the probability that the
free atoms of a species carry exactly a given set of heavy isotopes and all
other free atoms are the lightest isotope of their element.

* K[i, i] = gain_probability(species i, nothing)
* plain mode: K[j, i] = gain_probability(species i, channel j - species i),
  if channel j contains species i, else 0
* with `correct_overlaps`: K[j, i] = sum of gain_probability(species i, c)
  over all heavy sets c of the right nominal mass whose exact mass lies within
  the resolvable mass difference of channel j (see `picor.resolution`)

Since heavy isotopes only add mass, K is lower triangular in order of nominal
mass and `picor.solve` can solve it from light to heavy.

PICor 1.2.1 (`picor.legacy`) computed the diagonal and the off-diagonal
entries with two different functions and left the factor for the elements
outside the label difference out of the second (finding C1, fixed in 1.2.2).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from math import comb

import numpy as np

from picor.formula import Molecule
from picor.isotopes import IsotopeTable, element_of
from picor.labels import LabelItems, parse_label
from picor.resolution import gain_distribution, min_mass_difference
from picor.solve import forward_substitution

_logger = logging.getLogger(__name__)

Composition = Mapping[str, int]  # heavy isotope -> count


# --- The science: two functions ------------------------------------------------


def free_atoms(molecule: Molecule, species: Composition) -> dict[str, int]:
    """Element -> number of atoms of the species not taken by its tracer label."""
    free = dict(molecule.formula)
    for isotope, n in species.items():
        free[element_of(isotope)] -= n
    return free


def gain_probability(
    free: Mapping[str, int], gained: Composition, isotopes: IsotopeTable
) -> float:
    """P(the free atoms carry exactly `gained` heavy isotopes, all others lightest).

    Per element with n free atoms, of which k_1, k_2, ... become heavy isotopes
    1, 2, ... and the rest the lightest isotope:

        n! / (k_1! k_2! ... (n - k)!) * a_1^k_1 * a_2^k_2 * ... * a_light^(n - k)

    multiplied over *all* elements of the molecule, those without a gain too
    (k = 0 leaves a_light^n).
    """
    abundance = isotopes.abundance
    prob = 1.0
    for element, n in free.items():
        remaining = n
        for isotope, k in gained.items():
            if element_of(isotope) != element:
                continue
            if k > remaining:
                return 0.0
            prob *= comb(remaining, k) * float(abundance[isotope]) ** k
            remaining -= k
        prob *= float(abundance[isotopes.lightest[element]]) ** remaining
    return prob


# --- Building K ------------------------------------------------------------------


@dataclass(frozen=True)
class CorrectionModel:
    """Correction of one molecule and label set, ready to apply to measurements.

    Attributes
    ----------
    labels : tuple of str
        Label strings (column names), in the order given.
    order : tuple of int
        Indices into `labels` sorted by nominal mass (stable).
    nominal_shift : numpy.ndarray
        Nominal mass shift per label.
    matrix : numpy.ndarray
        K: matrix[j, i] = probability that species i is measured in channel j.
    correct_overlaps : bool
        Whether channels collect all compositions within the mass window.
    direct_overlaps : tuple of (str, str)
        Label pairs closer than the resolvable mass difference (only filled
        with `correct_overlaps`).
    """

    labels: tuple[str, ...]
    order: tuple[int, ...]
    nominal_shift: np.ndarray
    matrix: np.ndarray
    correct_overlaps: bool
    direct_overlaps: tuple[tuple[str, str], ...]

    @property
    def correction_factor(self) -> np.ndarray:
        """1 / K[i, i]: 1 / P(all free atoms of species i are light)."""
        return 1 / np.diag(self.matrix)

    def apply(self, values: np.ndarray, clip: bool = True) -> np.ndarray:
        """Correct measured values (samples x labels, in `labels` order).

        With `clip`, each channel is set to 0 when a subtraction makes it
        negative, as in PICor 1.2.1 (see `picor.solve`).
        """
        return forward_substitution(
            self.matrix, values, self.order, self.nominal_shift, clip=clip
        )


def build_model(
    isotopes: IsotopeTable,
    molecule: Molecule,
    labels: Sequence[str],
    correct_overlaps: bool = False,
    resolution: float = 60000,
    mz_calibration: float = 200,
) -> CorrectionModel:
    """Return the correction model of a molecule and label set (cached)."""
    return _build_model(
        isotopes,
        molecule,
        tuple(labels),
        bool(correct_overlaps),
        float(resolution),
        float(mz_calibration),
    )


@lru_cache(maxsize=256)
def _build_model(
    isotopes: IsotopeTable,
    molecule: Molecule,
    labels: tuple[str, ...],
    correct_overlaps: bool,
    resolution: float,
    mz_calibration: float,
) -> CorrectionModel:
    duplicates = sorted({s for s in labels if labels.count(s) > 1})
    if duplicates:
        raise ValueError(f"Labels listed more than once: {duplicates}")
    species = [_species(s, molecule, isotopes) for s in labels]
    shifts = np.array(
        [sum(n * isotopes.shift[iso] for iso, n in sp.items()) for sp in species],
        dtype=np.int64,
    )
    order = tuple(sorted(range(len(labels)), key=lambda k: shifts[k]))
    free = [free_atoms(molecule, sp) for sp in species]

    matrix = np.zeros((len(labels), len(labels)), dtype=np.float64)
    for i in range(len(labels)):
        matrix[i, i] = gain_probability(free[i], {}, isotopes)
    if correct_overlaps:
        window = min_mass_difference(
            _mass(molecule, {}, isotopes), molecule.charge, resolution, mz_calibration
        )
        _fill_overlaps(matrix, species, free, shifts, window, isotopes)
        overlaps = _direct_overlaps(labels, species, molecule, window, isotopes)
    else:
        _fill_plain(matrix, species, free, shifts, isotopes)
        overlaps = ()
    model = CorrectionModel(
        labels=labels,
        order=order,
        nominal_shift=shifts,
        matrix=matrix,
        correct_overlaps=correct_overlaps,
        direct_overlaps=overlaps,
    )
    _logger.debug("Built correction model for %s, labels %s", molecule, labels)
    return model


def _fill_plain(matrix, species, free, shifts, isotopes):
    for i, s in enumerate(species):
        for j, channel in enumerate(species):
            if shifts[j] <= shifts[i]:
                continue
            gained = {iso: channel.get(iso, 0) - s.get(iso, 0) for iso in channel | s}
            if any(n < 0 for n in gained.values()):
                continue  # channel j does not contain species i
            gained = {iso: n for iso, n in gained.items() if n}
            matrix[j, i] = gain_probability(free[i], gained, isotopes)


def _fill_overlaps(matrix, species, free, shifts, window, isotopes):
    delta = [_mass_delta(sp, isotopes) for sp in species]
    max_shift = int(shifts.max()) if len(shifts) else 0
    for i in range(len(species)):
        heavier = [j for j in range(len(species)) if shifts[j] > shifts[i]]
        if not heavier:
            continue
        gains = gain_distribution(
            free[i], isotopes, max_shift=max_shift - int(shifts[i])
        )
        for j in heavier:
            d = int(shifts[j] - shifts[i])
            target = delta[j] - delta[i]
            matrix[j, i] = sum(
                prob
                for mass_delta, prob in gains.get(d, ())
                if abs(mass_delta - target) < window
            )


def _direct_overlaps(labels, species, molecule, window, isotopes):
    masses = [_mass(molecule, sp, isotopes) for sp in species]
    return tuple(
        (labels[a], labels[b])
        for a in range(len(labels))
        for b in range(a + 1, len(labels))
        if abs(masses[a] - masses[b]) < window
    )


def _species(label: str, molecule: Molecule, isotopes: IsotopeTable) -> dict[str, int]:
    """Heavy isotope -> count of a label string, checked against the molecule."""
    items: LabelItems = parse_label(label)
    counts = molecule.counts
    per_element: dict[str, int] = {}
    for isotope, n in items:
        if isotope not in isotopes.mass:
            raise ValueError(f"Label {label!r}: isotope {isotope} not in isotopes file")
        element = element_of(isotope)
        if element not in counts:
            raise ValueError(f"Label {label!r}: molecule has no {element}")
        if isotope == isotopes.lightest[element]:
            raise ValueError(
                f"Label {label!r}: {isotope} is the lightest isotope of {element}; "
                "labels name heavy isotopes only"
            )
        per_element[element] = per_element.get(element, 0) + n
        if per_element[element] > counts[element]:
            raise ValueError(
                f"Label {label!r}: more {element} isotopes than {element} atoms "
                f"({counts[element]})"
            )
    return dict(items)


def _mass_delta(species: Composition, isotopes: IsotopeTable) -> float:
    """Exact mass gained by the heavy isotopes of a composition."""
    mass, lightest = isotopes.mass, isotopes.lightest
    return sum(
        n * float(mass[iso] - mass[lightest[element_of(iso)]])
        for iso, n in species.items()
    )


def _mass(molecule: Molecule, species: Composition, isotopes: IsotopeTable) -> float:
    """Exact mass of a composition, counting every element of the formula."""
    light = sum(
        n * float(isotopes.mass[isotopes.lightest[element]])
        for element, n in molecule.formula
    )
    return light + _mass_delta(species, isotopes)
