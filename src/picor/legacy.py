"""The correction of PICor 1.2.1, ported without changing its numbers.

This is the published algorithm (Dietze et al., Anal Bioanal Chem). It is
kept as the reference against which the new correction is validated, so its
order of operations and its peculiarities are reproduced on purpose:

* Labels are sorted by nominal mass. For each label in turn its value is
  multiplied by 1 / P(all its unlabelled atoms are the lightest isotope),
  then `transition * value` is subtracted from every heavier label, which is
  clipped to 0 after each subtraction.
* Without resolution correction a transition label1 -> label2 exists only
  when label2 contains label1 (every isotope count at least as large).
* With resolution correction a transition is the sum over all isotope
  combinations of the mass difference that end within 1.66 FWHM (Orbitrap
  model) of label2, and only for nominal differences of 1 to 4.
* The lightest isotope of an element is the alphabetically first isotope
  name, and the isotopologue mass only counts the elements H, C, N, O, Si, P
  and S. A label with two isotopes of one element (O17 and O18) is not
  counted consistently.

The expensive parts (transition probabilities, masses) are computed once per
molecule and label set and kept in a `LegacyModel`; applying the model to the
measured values is a short loop over labels with numpy columns.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import reduce
from itertools import permutations
from operator import mul

import numpy as np
from scipy.special import binom

from picor.formula import Molecule
from picor.isotopes import IsotopeTable, element_of
from picor.labels import LabelItems, check_label, nominal_shift, parse_label

_logger = logging.getLogger(__name__)

# PICor 1.2.1 maps elements to their light isotope with this fixed table when
# it computes isotopologue masses; other elements do not enter the mass.
LIGHT_ISOTOPE_NAMES = {
    "H": "H01",
    "C": "C12",
    "N": "N14",
    "O": "O16",
    "Si": "Si28",
    "P": "P31",
    "S": "S32",
}
# Nominal mass differences from this value on get no resolution-dependent transition.
INDIRECT_OVERLAP_CUTOFF = 5
# A peak counts as resolved from another at this many FWHM.
RESOLVED_FWHM_FACTOR = 1.66


@dataclass(frozen=True)
class LegacyModel:
    """Correction of one molecule and label set, ready to apply to measurements.

    Attributes
    ----------
    labels : tuple of str
        Label strings (column names), in the order given.
    order : tuple of int
        Indices into `labels` sorted by nominal mass (stable).
    nominal_shift : numpy.ndarray
        Nominal mass shift per label.
    correction_factor : numpy.ndarray
        1 / P(all unlabelled atoms light) per label.
    transition : numpy.ndarray
        transition[i, j]: fraction of label i measured as label j; only used
        when label j is heavier than label i.
    direct_overlaps : tuple of (str, str)
        Label pairs closer than the resolvable mass difference (only filled
        with resolution correction).
    """

    labels: tuple[str, ...]
    order: tuple[int, ...]
    nominal_shift: np.ndarray
    correction_factor: np.ndarray
    transition: np.ndarray
    resolution_correction: bool
    direct_overlaps: tuple[tuple[str, str], ...]

    def apply(self, values: np.ndarray) -> np.ndarray:
        """Correct measured values (samples x labels, in `labels` order)."""
        data = np.array(values, dtype=np.float64, copy=True)
        if data.ndim != 2 or data.shape[1] != len(self.labels):
            raise ValueError(
                f"values must have shape (samples, {len(self.labels)}), "
                f"got {data.shape}"
            )
        for position, i in enumerate(self.order):
            data[:, i] = self.correction_factor[i] * data[:, i]
            for j in self.order[position + 1 :]:
                if self.nominal_shift[j] <= self.nominal_shift[i]:
                    continue
                data[:, j] = data[:, j] - self.transition[i, j] * data[:, i]
                np.maximum(data[:, j], 0, out=data[:, j], where=~np.isnan(data[:, j]))
        return data


def build_legacy_model(
    isotopes: IsotopeTable,
    molecule: Molecule,
    labels: Sequence[str],
    resolution_correction: bool = False,
    resolution: float = 60000,
    mz_calibration: float = 200,
) -> LegacyModel:
    """Compute correction factors and transitions of PICor 1.2.1 for a label set."""
    calc = _LegacyCalculator(isotopes, molecule, resolution, mz_calibration)
    label_strings = tuple(labels)
    duplicates = sorted({s for s in label_strings if label_strings.count(s) > 1})
    if duplicates:
        raise ValueError(f"Labels listed more than once: {duplicates}")
    items = []
    for string in label_strings:
        parsed = parse_label(string)
        check_label(parsed, molecule, isotopes)
        items.append(parsed)
    shifts = np.array([nominal_shift(it, isotopes) for it in items], dtype=np.int64)
    order = tuple(sorted(range(len(items)), key=lambda k: shifts[k]))

    factors = np.array([calc.correction_factor(it) for it in items], dtype=np.float64)
    if not (factors >= 1).all():  # also catches NaN (missing abundance)
        raise ValueError("Correction factor should be greater or equal 1")
    transition = np.zeros((len(items), len(items)), dtype=np.float64)
    for i in range(len(items)):
        for j in range(len(items)):
            if shifts[i] >= shifts[j]:
                continue
            if resolution_correction:
                transition[i, j] = calc.indirect_overlap_prob(items[i], items[j])
            else:
                difference = _combine(items[j], items[i], -1)
                transition[i, j] = calc.label_diff_prob(items[i], difference)

    overlaps: list[tuple[str, str]] = []
    if resolution_correction:
        for a, b in permutations(order, 2):
            if calc.is_overlap(items[a], items[b]):
                overlaps.append((label_strings[a], label_strings[b]))

    return LegacyModel(
        labels=label_strings,
        order=order,
        nominal_shift=shifts,
        correction_factor=factors,
        transition=transition,
        resolution_correction=bool(resolution_correction),
        direct_overlaps=tuple(overlaps),
    )


def _combine(a: LabelItems, b: LabelItems, sign: int) -> LabelItems:
    """a + sign * b with the isotope order pandas gives in PICor 1.2.1.

    pandas keeps the order when both labels list the same isotopes in the
    same order or one of them is empty, and sorts the union otherwise.
    """
    da, db = dict(a), dict(b)
    if not a:
        keys = [k for k, _ in b]
    elif not b or [k for k, _ in a] == [k for k, _ in b]:
        keys = [k for k, _ in a]
    else:
        keys = sorted(set(da) | set(db))
    combined = ((k, da.get(k, 0) + sign * db.get(k, 0)) for k in keys)
    return tuple((k, n) for k, n in combined if n != 0)


class _LegacyCalculator:
    """Probabilities and masses of PICor 1.2.1 for one molecule, with caches."""

    def __init__(self, isotopes, molecule, resolution, mz_calibration):
        self.isotopes = isotopes
        self.molecule = molecule
        self.counts = molecule.counts
        self._mass_cache: dict[LabelItems, float] = {}
        self._transition_labels: dict[int, list[LabelItems]] = {}
        molecule_mass = self.isotopologue_mass(())
        if molecule_mass < 0:
            raise ValueError("'mass' must be positive.")
        if molecule.charge == 0:
            raise ValueError(
                "'charge' cannot be 0, change in metabolites.csv file is required."
            )
        self.min_mass_diff = _min_mass_diff(
            molecule_mass, molecule.charge, float(mz_calibration), float(resolution)
        )

    def lightest(self, element: str) -> str:
        return min(self.isotopes.element_isotopes[element])

    def correction_factor(self, label: LabelItems) -> float:
        atom_label = {element_of(isotope): n for isotope, n in label}
        abundance = self.isotopes.abundance
        prob = {}
        for elem, n_elem in self.molecule.formula:
            n_atom = n_elem - atom_label[elem] if elem in atom_label else n_elem
            prob[elem] = abundance[self.lightest(elem)] ** n_atom
        return 1 / reduce(mul, prob.values())

    def label_diff_prob(self, label: LabelItems, difference: LabelItems) -> float:
        if not difference:
            return 0
        if any(n < 0 for _, n in difference):
            return 0
        abundance = self.isotopes.abundance
        n_label_of = dict(label)
        prob = []
        for isotope, n_diff in difference:
            elem = element_of(isotope)
            n_label = n_label_of.get(isotope, 0)
            n_unlab = self.counts[elem] - n_label - n_diff
            trans_pr = binom(self.counts[elem] - n_label, n_diff)
            trans_pr *= abundance[isotope] ** n_diff
            trans_pr *= abundance[self.lightest(elem)] ** n_unlab
            prob.append(trans_pr)
        prob_total = reduce(mul, prob)
        if prob_total > 1:
            raise ValueError("Transition probability greater than 1")
        return prob_total

    def isotopologue_mass(self, label: LabelItems) -> float:
        cached = self._mass_cache.get(label)
        if cached is not None:
            return cached
        molecule_light = {
            LIGHT_ISOTOPE_NAMES.get(elem, elem): n for elem, n in self.molecule.formula
        }
        difference = dict(molecule_light)
        for heavy, n_heavy in label:
            light = self.lightest(element_of(heavy))
            difference[light] = molecule_light[light] - n_heavy
        present = dict(difference)
        present.update(label)
        if len(present) != len(difference) + len(label):
            raise ValueError(
                "Label contains a light isotope; not supported by PICor 1.2.1"
            )
        mass = self.isotopes.mass
        terms = [mass[k] * present[k] for k in sorted(present) if k in mass]
        value = float(np.array(terms, dtype=np.float64).sum())
        self._mass_cache[label] = value
        return value

    def is_overlap(self, label1: LabelItems, label2: LabelItems) -> bool:
        difference = self.isotopologue_mass(label1) - self.isotopologue_mass(label2)
        return abs(difference) < self.min_mass_diff

    def transition_labels(self, mass_diff: int) -> list[LabelItems]:
        """Isotope combinations with this nominal mass, in itertools.product order."""
        if mass_diff not in self._transition_labels:
            members = [
                isotope
                for elem, _ in self.molecule.formula
                for isotope in self.isotopes.element_isotopes[elem]
                if self.isotopes.shift[isotope] > 0
            ]
            found = []
            for combination in _compositions(
                [self.isotopes.shift[m] for m in members], mass_diff
            ):
                items = tuple(
                    (m, n) for m, n in zip(members, combination, strict=True) if n
                )
                try:
                    check_label(items, self.molecule, self.isotopes)
                except ValueError:
                    continue
                found.append(items)
            self._transition_labels[mass_diff] = found
        return self._transition_labels[mass_diff]

    def indirect_overlap_prob(self, label1: LabelItems, label2: LabelItems) -> float:
        coarse = nominal_shift(label2, self.isotopes) - nominal_shift(
            label1, self.isotopes
        )
        if coarse <= 0 or coarse >= INDIRECT_OVERLAP_CUTOFF:
            return 0
        probs = []
        for trans in self.transition_labels(coarse):
            modified = _combine(label1, trans, +1)
            try:
                check_label(modified, self.molecule, self.isotopes)
            except ValueError as error:
                if "Too many atoms in label." in str(error):
                    continue
                raise
            if self.is_overlap(modified, label2):
                prob = self.label_diff_prob(label1, trans)
                _logger.debug(f"For trans label {trans}: {prob}")
                probs.append(prob)
        return sum(probs)


def _compositions(shifts: list[int], total: int) -> Iterator[tuple[int, ...]]:
    """Count vectors c with sum(c * shifts) == total, each count 0..total.

    Same order as filtering itertools.product(range(total + 1), repeat=n),
    without walking through all (total + 1) ** n combinations.
    """
    n = len(shifts)
    counts = [0] * n

    def walk(position: int, remaining: int) -> Iterator[tuple[int, ...]]:
        if position == n:
            if remaining == 0:
                yield tuple(counts)
            return
        for count in range(total + 1):
            used = count * shifts[position]
            if used > remaining:
                break
            counts[position] = count
            yield from walk(position + 1, remaining - used)
        counts[position] = 0

    return walk(0, total)


def _min_mass_diff(mass: float, charge: int, mz_cal: float, resolution: float) -> float:
    mz = abs(mass / charge)
    if mz_cal < 0 or mz <= 0 or resolution <= 0:
        raise ValueError("Arguments must be positive")
    fwhm = mz ** (3 / 2) / (resolution * mz_cal**0.5)
    return RESOLVED_FWHM_FACTOR * abs(charge) * fwhm
