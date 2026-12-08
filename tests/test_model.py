"""Known-answer tests of the new correction (model, resolution, solve).

Expected values never come from PICor's own probability code:

* plain mode and ultra-high resolution: the exact channel formula of
  test_known_answer.py (`_exact_channel`, binomials written out per element);
* low resolution: every composition of the same nominal mass lands in one
  channel, so a species' channels are the coefficients of the polynomial
  prod_e (sum_iso a_iso z^shift_iso)^free_e, computed with numpy.polynomial.

The cases are the ones on which PICor 1.2.1 fails (finding C1), plus shifts of
5 and more, which 1.2.1 drops in resolution mode.
"""

from __future__ import annotations

from math import comb

import numpy as np
import numpy.polynomial.polynomial as P
import pytest

from picor.formula import Molecule, parse_formula
from picor.isotopes import load_isotopes
from picor.model import build_model, free_atoms, gain_probability
from picor.resolution import dropped_probability, gain_distribution
from tests.test_known_answer import CASES, FORMULAS, _c13_labels, _measured

ISO = load_isotopes()
RTOL = 1e-10


def _molecule(formula: str, charge: int = 1) -> Molecule:
    return Molecule(formula=tuple(parse_formula(formula).items()), charge=charge)


# --- Plain mode ------------------------------------------------------------------


@pytest.mark.parametrize("case", CASES)
def test_plain_recovers_mixture(case):
    name, labels, mixture = CASES[case]
    molecule = _molecule(FORMULAS[name])
    truth = np.array([mixture.get(lab, 0.0) for lab in labels])
    measured = _measured(molecule, labels, mixture)
    # The forward model is fully resolved fine structure; the 13C/15N and
    # 13C/2H grids contain labels of equal nominal mass, which plain mode only
    # accepts with a resolution that separates them.
    model = build_model(ISO, molecule, labels, resolution=1e9)
    for clip in (True, False):
        got = model.apply(measured[np.newaxis, :], clip=clip)[0]
        np.testing.assert_allclose(got, truth, rtol=RTOL, atol=RTOL)


@pytest.mark.parametrize("case", CASES)
def test_ultra_high_resolution_equals_plain(case):
    """Nothing overlaps at R = 1e9, so overlap correction must equal plain mode."""
    name, labels, _ = CASES[case]
    molecule = _molecule(FORMULAS[name])
    plain = build_model(ISO, molecule, labels, resolution=1e9).matrix
    resolved = build_model(ISO, molecule, labels, True, resolution=1e9).matrix
    np.testing.assert_allclose(resolved, plain, rtol=1e-12, atol=0)


def test_gain_probability_hand_value():
    """NAD, species 'No label' -> channel '1C13', by hand:
    21 * 0.0107 * 0.9893^20 * P(all H, N, O light) * 1 (P)."""
    nad = _molecule(FORMULAS["NAD"])
    ab = ISO.abundance
    expected = (
        21 * 0.0107 * 0.9893**20 * ab["H01"] ** 28 * ab["N14"] ** 7 * ab["O16"] ** 14
    )
    got = gain_probability(free_atoms(nad, {}), {"C13": 1}, ISO)
    assert got == pytest.approx(expected, rel=1e-13)
    assert got == pytest.approx(0.1702, abs=1e-4)


def test_gain_probability_two_isotopes_of_one_element():
    """O17 and O18 together: multinomial, the light factor counted once."""
    ab = ISO.abundance
    free = {"O": 14}
    expected = 14 * 13 * ab["O17"] * ab["O18"] * ab["O16"] ** 12  # 14! / (1! 1! 12!)
    assert gain_probability(free, {"O17": 1, "O18": 1}, ISO) == pytest.approx(
        expected, rel=1e-13
    )


# --- Low resolution (nominal-mass channels) --------------------------------------


def _nominal_spectrum(free: dict[str, int], length: int) -> np.ndarray:
    """Coefficient k: P(free atoms add nominal mass k). Independent of picor.model."""
    spectrum = np.array([1.0])
    for element, n in free.items():
        per_atom = np.zeros(
            1 + max(ISO.shift[i] for i in ISO.element_isotopes[element])
        )
        for isotope in ISO.element_isotopes[element]:
            per_atom[ISO.shift[isotope]] += ISO.abundance[isotope]
        spectrum = P.polymul(spectrum, P.polypow(per_atom, n))[:length]
    return np.pad(spectrum, (0, max(0, length - len(spectrum))))


def _low_res_measured(
    formula: str, n_c13: int, mixture: dict[int, float]
) -> np.ndarray:
    """Channels No label .. n_c13 C13 at nominal resolution for a 13C mixture."""
    counts = parse_formula(formula)
    y = np.zeros(n_c13 + 1)
    for k, x in mixture.items():
        free = dict(counts, C=counts["C"] - k)
        y[k:] += x * _nominal_spectrum(free, n_c13 + 1 - k)
    return y


LOW_RES_CASES = {
    "NAD_M0-M3": ("NAD", 6, {0: 0.5, 3: 0.5}),
    "NAD_M0-M1-M5": ("NAD", 6, {0: 0.8, 1: 0.05, 5: 0.15}),
    "ATP_binomial": ("ATP", 10, {k: comb(10, k) / 2**10 for k in range(11)}),
    "AcCoA_M0-M2": ("AcCoA", 4, {0: 0.6, 2: 0.4}),
    "AcCoA_M0-M7": ("AcCoA", 8, {0: 0.6, 2: 0.1, 7: 0.3}),
    "GSSG_M0-M1-M4": ("GSSG", 6, {0: 0.6, 1: 0.1, 4: 0.3}),
}


@pytest.mark.parametrize("case", LOW_RES_CASES)
def test_low_resolution_recovers_mixture(case):
    """R = 1000: all compositions of one nominal mass are measured together.
    Includes shifts >= 5, which PICor 1.2.1 ignores in resolution mode."""
    name, n, mixture = LOW_RES_CASES[case]
    molecule = _molecule(FORMULAS[name])
    labels = _c13_labels(n)
    truth = np.array([mixture.get(k, 0.0) for k in range(n + 1)])
    measured = _low_res_measured(FORMULAS[name], n, mixture)
    model = build_model(ISO, molecule, labels, True, resolution=1000)
    got = model.apply(measured[np.newaxis, :], clip=False)[0]
    np.testing.assert_allclose(got, truth, rtol=RTOL, atol=RTOL)


def test_low_resolution_forward_model_matches_plain_at_q():
    """Sanity check of the nominal forward model: coefficient 0 is P(all light)."""
    counts = parse_formula(FORMULAS["NAD"])
    ab = ISO.abundance
    q = ab["C12"] ** 21 * ab["H01"] ** 28 * ab["N14"] ** 7 * ab["O16"] ** 14
    assert _nominal_spectrum(counts, 1)[0] == pytest.approx(q, rel=1e-13)


# --- Pruning of the heavy-isotope sets --------------------------------------------


@pytest.mark.parametrize(
    "formula, max_shift",
    [
        (FORMULAS["NAD"], 21),
        (FORMULAS["AcCoA"], 23),
        ("C46H84N15O14", 46),  # the peptide K(ac)QLATK(ac)AAR
    ],
)
def test_pruned_sets_are_negligible(formula, max_shift):
    """Dropped probability is bounded far below float precision of the sums,
    and the kept sets add up to the exact total up to that bound."""
    free = parse_formula(formula)
    dropped = dropped_probability(free, ISO, max_shift)
    assert dropped < 1e-15
    kept = sum(
        p for sets in gain_distribution(free, ISO, max_shift).values() for _, p in sets
    )
    exact = _nominal_spectrum(free, max_shift + 1).sum()
    assert abs(exact - kept) <= dropped + 1e-14


# --- Inputs ------------------------------------------------------------------------


def test_label_more_isotopes_than_atoms():
    with pytest.raises(ValueError, match="more O isotopes than O atoms"):
        build_model(ISO, _molecule("C3H7O2"), ["No label", "1O17 2O18"])


def test_label_with_lightest_isotope():
    with pytest.raises(ValueError, match="lightest isotope"):
        build_model(ISO, _molecule("C3H7O2"), ["No label", "2C12"])


def test_model_is_cached():
    molecule = _molecule(FORMULAS["NAD"])
    labels = _c13_labels(3)
    assert build_model(ISO, molecule, labels) is build_model(
        ISO, molecule, tuple(labels)
    )
