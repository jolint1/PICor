"""Labels of the same nominal mass: refuse when unresolved, merge on request.

Case: acetyl-CoA with 13C and 34S tracers. 2C13 and 1S34 (and every 13C(n+2) /
13C(n) 34S pair) share a nominal mass and differ by 10.9 mDa.

Expected values never come from picor.model:

* the measurement is the plain-mode forward model of test_known_answer.py
  (`_exact_channel`, binomials written out per element): every composition is
  its own fine-structure peak, every other atom light;
* a merged channel 'A|B' is one peak holding both compositions, so its
  measurement is the sum of their exact channels;
* the windows are the Orbitrap rule (1.66 FWHM, FWHM = (m/z)^1.5 / (R sqrt(200)))
  evaluated by hand below, with the masses from the isotopes file.

What was found before (2026-12-08): PICor 1.2.1 and modernize computed an
unresolved pair as two independent species (plain mode: no check at all; overlap
mode: a warning). With the merged peak in both columns both species came out
~2x too high and the next heavier channel 26-47 % too low.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from picor.formula import Molecule, parse_formula
from picor.isotope_correction import calc_isotopologue_correction
from picor.isotopes import load_isotopes
from picor.model import build_model
from tests.test_known_answer import FORMULAS, _counts, _exact_channel

ISO = load_isotopes()
RTOL = 1e-10


def _accoa(charge: int = 1) -> Molecule:
    return Molecule(formula=tuple(parse_formula(FORMULAS["AcCoA"]).items()), charge=charge)


def _measured(molecule, labels, mixture):
    """Exact channels; a merged label 'A|B' is the sum of its alternatives."""
    return np.array(
        [
            sum(
                x * _exact_channel(molecule, _counts(s), _counts(alt))
                for s, x in mixture.items()
                for alt in label.split("|")
            )
            for label in labels
        ]
    )


# --- Hand check of the numbers the refusal rests on --------------------------------


def test_mass_difference_and_windows_by_hand():
    """34S - 32S vs 2 x (13C - 12C), and the window at m/z ~809 (1+) and ~405 (2+)."""
    m = ISO.mass
    dm = 2 * (m["C13"] - m["C12"]) - (m["S34"] - m["S32"])
    assert dm == pytest.approx(0.010914, abs=1e-6)
    mz1 = 809.1258  # monoisotopic mass of C23H38N7O17P3S, all lightest isotopes
    fwhm_1 = mz1**1.5 / (240000 * 200**0.5)
    assert 1.66 * fwhm_1 == pytest.approx(0.011257, abs=1e-6)  # > dm: one peak
    fwhm_2 = (mz1 / 2) ** 1.5 / (240000 * 200**0.5)
    assert 2 * 1.66 * fwhm_2 == pytest.approx(0.007960, abs=1e-6)  # < dm: resolved


# --- Refusal ------------------------------------------------------------------------

DUAL = ["No label", "1C13", "2C13", "1S34", "1C13 1S34"]


@pytest.mark.parametrize("correct_overlaps", [False, True])
def test_unresolved_pair_is_refused(correct_overlaps):
    """240k @ 200, 1+ ion: 2C13 and 1S34 are one peak (window 11.3 > 10.9 mDa)."""
    with pytest.raises(ValueError, match=r"'2C13' and '1S34'.*same nominal mass") as err:
        build_model(ISO, _accoa(), DUAL, correct_overlaps, resolution=240000)
    message = str(err.value)
    assert "10.9 mDa" in message and "11.3 mDa" in message
    assert "2C13|1S34" in message  # tells how to merge


def test_plain_mode_without_resolution_is_refused():
    """Plain mode has no resolution to check against: it must ask for one."""
    with pytest.raises(ValueError, match="resolution"):
        build_model(ISO, _accoa(), DUAL)


def test_identical_compositions_are_refused():
    with pytest.raises(ValueError, match="same composition"):
        build_model(ISO, _accoa(), ["No label", "1C13 1S34", "1S34 1C13"], resolution=1e9)


def test_doubly_charged_ion_is_resolved_at_240k():
    """2+ ion: window 8.0 mDa < 10.9 mDa, so the same labels are accepted."""
    build_model(ISO, _accoa(charge=2), DUAL, resolution=240000)
    build_model(ISO, _accoa(charge=2), DUAL, True, resolution=240000)


def test_resolved_dual_tracer_recovers_mixture():
    """480k @ 200 (window 5.6 mDa): separate fine-structure peaks correct exactly."""
    molecule = _accoa()
    labels = ["No label", "1C13", "2C13", "1S34", "1C13 1S34", "4C13", "2C13 1S34"]
    mixture = {"No label": 0.5, "2C13": 0.2, "1S34": 0.15, "2C13 1S34": 0.15}
    truth = np.array([mixture.get(lab, 0.0) for lab in labels])
    model = build_model(ISO, molecule, labels, resolution=480000)
    got = model.apply(_measured(molecule, labels, mixture)[np.newaxis, :], clip=False)[0]
    np.testing.assert_allclose(got, truth, rtol=RTOL, atol=RTOL)


def test_calc_refuses_unresolved_pair():
    data = pd.DataFrame({label: [1.0] for label in DUAL})
    with pytest.raises(ValueError, match="same nominal mass"):
        calc_isotopologue_correction(data, "AcCoA", resolution=240000)


# --- Merged channel -----------------------------------------------------------------

MERGED = ["No label", "1C13", "2C13|1S34", "3C13|1C13 1S34", "4C13|2C13 1S34"]


def _merged_truth(mixture):
    return np.array(
        [sum(mixture.get(alt, 0.0) for alt in label.split("|")) for label in MERGED]
    )


@pytest.mark.parametrize(
    "mixture",
    [
        {"No label": 0.5, "2C13": 0.3, "1S34": 0.1, "2C13 1S34": 0.1},
        {"No label": 0.5, "2C13": 0.05, "1S34": 0.35, "4C13": 0.1},
        {"No label": 0.6, "1C13": 0.1, "3C13": 0.1, "1C13 1S34": 0.1, "4C13": 0.1},
    ],
)
def test_merged_channel_bounds_contain_truth(mixture):
    """Whatever the split, the true sums lie within the reported bounds."""
    molecule = _accoa()
    model = build_model(ISO, molecule, MERGED, resolution=240000)
    measured = _measured(molecule, MERGED, mixture)[np.newaxis, :]
    truth = _merged_truth(mixture)
    central = model.apply(measured, clip=False)[0]
    low, high = (b[0] for b in model.apply_bounds(measured, clip=False))
    tol = 1e-12
    assert np.all(low <= truth + tol) and np.all(truth <= high + tol)
    assert np.all(low <= central + tol) and np.all(central <= high + tol)


def test_lightest_merged_channel_range_by_hand():
    """'2C13|1S34' is the lightest merged channel: x = r / K_ii, r the same for
    every split, so high / low = K_ii(2C13) / K_ii(1S34). The species differ
    only in free C and S (2C13: 21 C, 1 S free; 1S34: 23 C, 0 S free):
    K_ii(2C13) / K_ii(1S34) = a(S32) / a(C12)^2 = 0.9499 / 0.9893^2 = 0.97058.
    (Heavier channels get split-dependent spill-over and can vary much more:
    ~+-10 % for 0.1 of M+4 next to 0.4 of M+2.)"""
    molecule = _accoa()
    mixture = {"No label": 0.5, "2C13": 0.3, "1S34": 0.1, "2C13 1S34": 0.1}
    model = build_model(ISO, molecule, MERGED, resolution=240000)
    measured = _measured(molecule, MERGED, mixture)[np.newaxis, :]
    low, high = (b[0] for b in model.apply_bounds(measured, clip=False))
    k = MERGED.index("2C13|1S34")
    assert low[k] / high[k] == pytest.approx(0.9499 / 0.9893**2, rel=1e-12)


@pytest.mark.parametrize("alternative", ["2C13", "1S34"])
def test_merged_channel_pure_split_is_exact_at_a_bound(alternative):
    """A merged peak that is all one alternative: per column, the truth is one
    of the two bounds (the bounds are per column, from different splits)."""
    molecule = _accoa()
    mixture = {"No label": 0.6, alternative: 0.4}
    model = build_model(ISO, molecule, MERGED, resolution=240000)
    measured = _measured(molecule, MERGED, mixture)[np.newaxis, :]
    truth = _merged_truth(mixture)
    low, high = (b[0] for b in model.apply_bounds(measured, clip=False))
    at_low = np.isclose(low, truth, rtol=RTOL, atol=RTOL)
    at_high = np.isclose(high, truth, rtol=RTOL, atol=RTOL)
    assert np.all(at_low | at_high), (low, high, truth)


def test_merged_alternatives_must_share_nominal_mass():
    with pytest.raises(ValueError, match="nominal mass"):
        build_model(ISO, _accoa(), ["No label", "1C13|1S34"])


def test_merged_channel_in_calc_adds_bound_columns():
    molecule = _accoa()
    mixture = {"No label": 0.5, "2C13": 0.3, "1S34": 0.1, "2C13 1S34": 0.1}
    data = pd.DataFrame([_measured(molecule, MERGED, mixture)], columns=MERGED)
    out = calc_isotopologue_correction(data, "AcCoA", resolution=240000, clip=False)
    assert "2C13|1S34 (lower)" in out.columns and "2C13|1S34 (upper)" in out.columns
    assert "No label (lower)" not in out.columns  # lighter than every merged channel
    assert "1C13 (lower)" not in out.columns
    truth = _merged_truth(mixture)
    for k, label in enumerate(MERGED):
        if f"{label} (lower)" in out.columns:
            assert out[f"{label} (lower)"][0] <= truth[k] + 1e-12
            assert truth[k] <= out[f"{label} (upper)"][0] + 1e-12
