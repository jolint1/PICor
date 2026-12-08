"""Known-answer tests: exact spectra of a known mixture must correct back to it.

The measured value of a label column is taken as PICor's plain mode assumes it:
the intensity of exactly that isotopic composition, every other atom of the
molecule being its lightest isotope (a fully resolved fine-structure peak).
For a mixture x of labelled species S, channel L is

    meas[L] = sum over S contained in L of x[S] * prod over elements e of
              C(n_e - S_e, L_e - S_e) * a_heavy^(L_e - S_e) * a_light^(n_e - L_e)

(for an element without tracer S_e = L_e = 0, which leaves a_light^n_e).
A correct correction returns x to numerical precision.

Finding C1 (review 2026-11-13; reproduced for SiTrace on 2026-12-03): PICor
1.2.1, and so `picor.legacy`, computes transition[i, j] only over the elements
in the label difference j - i. The factor P(all other atoms light) is left out,
although the channel the spill-over is subtracted from carries it. The
subtracted spill-over is therefore too large by 1 / P(other atoms light):
1.065 for NAD, 1.13 for CoA. The clipping at 0 in `LegacyModel.apply` hides
this when the true heavier species is absent.

* `test_legacy_transition_bias_is_p_other_light` pins the size of the error.
* `test_legacy_with_fixed_transition_recovers_mixture` shows it is the only
  error: with the missing factor added, the legacy loop recovers every mixture.
* `test_legacy_recovers_mixture*` are the actual known-answer tests. They fail
  for the legacy algorithm (strict xfail) and are the acceptance tests for the
  new correction.
"""

from __future__ import annotations

from math import comb

import numpy as np
import pytest

from picor.formula import Molecule, parse_formula
from picor.isotopes import element_of, load_isotopes
from picor.legacy import build_legacy_model
from picor.labels import parse_label

ISO = load_isotopes()
RTOL = 1e-10

# Molecules with many N/O/P/S atoms, so that P(other atoms light) is far from 1.
FORMULAS = {
    "NAD": "C21H28N7O14P2",
    "ATP": "C10H16N5O13P3",
    "CoA": "C21H36N7O16P3S1",
    "AcCoA": "C23H38N7O17P3S1",
    "SAM": "C15H22N6O5S1",
    "GSSG": "C20H32N6O12S2",
}


def _molecule(name: str) -> Molecule:
    return Molecule(formula=tuple(parse_formula(FORMULAS[name]).items()), charge=1)


def _light(element: str) -> str:
    return min(ISO.element_isotopes[element], key=lambda iso: ISO.mass[iso])


def _label(counts: dict[str, int]) -> str:
    parts = [f"{n}{iso}" for iso, n in counts.items() if n]
    return " ".join(parts) if parts else "No label"


def _counts(label: str) -> dict[str, int]:
    return dict(parse_label(label))


def _exact_channel(molecule: Molecule, species: dict[str, int], channel: dict[str, int]) -> float:
    """Intensity of species `species` (heavy isotope counts) in channel `channel`."""
    ab = ISO.abundance
    tracer_of = {element_of(iso): iso for iso in {**species, **channel}}
    prob = 1.0
    for element, n in molecule.formula:
        tracer = tracer_of.get(element)
        if tracer is None:
            prob *= ab[_light(element)] ** n
            continue
        s, c = species.get(tracer, 0), channel.get(tracer, 0)
        if c < s:
            return 0.0
        prob *= comb(n - s, c - s) * ab[tracer] ** (c - s) * ab[_light(element)] ** (n - c)
    return prob


def _measured(molecule: Molecule, labels: list[str], mixture: dict[str, float]) -> np.ndarray:
    return np.array(
        [
            sum(x * _exact_channel(molecule, _counts(s), _counts(lab)) for s, x in mixture.items())
            for lab in labels
        ]
    )


def _p_other_light(molecule: Molecule, label_i: str, label_j: str) -> float:
    """P(atoms not in the difference j - i are light), outside label i's heavy atoms."""
    li, lj = _counts(label_i), _counts(label_j)
    diff_elements = {element_of(iso) for iso in lj if lj[iso] - li.get(iso, 0) > 0}
    heavy_in_i = {element_of(iso): n for iso, n in li.items()}
    prob = 1.0
    for element, n in molecule.formula:
        if element not in diff_elements:
            prob *= ISO.abundance[_light(element)] ** (n - heavy_in_i.get(element, 0))
    return prob


def _sequential(model, values: np.ndarray, transition: np.ndarray, clip: bool) -> np.ndarray:
    """The loop of LegacyModel.apply with a given transition matrix, clipping optional."""
    data = np.array(values, dtype=np.float64, ndmin=2, copy=True)
    for position, i in enumerate(model.order):
        data[:, i] *= model.correction_factor[i]
        for j in model.order[position + 1 :]:
            if model.nominal_shift[j] > model.nominal_shift[i]:
                data[:, j] -= transition[i, j] * data[:, i]
                if clip:
                    np.maximum(data[:, j], 0, out=data[:, j])
    return data[0]


def _c13_labels(n: int) -> list[str]:
    return ["No label"] + [f"{k}C13" for k in range(1, n + 1)]


def _grid_labels(tracers: dict[str, int]) -> list[str]:
    (t1, m1), (t2, m2) = tracers.items()
    return [_label({t1: a, t2: b}) for a in range(m1 + 1) for b in range(m2 + 1)]


# (molecule, labels, mixture as {label: fraction})
CASES = {
    # The SiTrace case of 2026-12-03.
    "NAD_M0-M3": ("NAD", _c13_labels(6), {"No label": 0.5, "3C13": 0.5}),
    "NAD_M0-M1-M5": ("NAD", _c13_labels(6), {"No label": 0.8, "1C13": 0.05, "5C13": 0.15}),
    "ATP_M0-M1-M10": ("ATP", _c13_labels(10), {"No label": 0.8, "1C13": 0.05, "10C13": 0.15}),
    "ATP_binomial": (
        "ATP",
        _c13_labels(10),
        {_c13_labels(10)[k]: comb(10, k) / 2**10 for k in range(11)},
    ),
    "CoA_M0-M1-M2": ("CoA", _c13_labels(4), {"No label": 0.8, "1C13": 0.05, "2C13": 0.15}),
    "AcCoA_M0-M2": ("AcCoA", _c13_labels(4), {"No label": 0.6, "2C13": 0.4}),
    "SAM_M0-M5": ("SAM", _c13_labels(6), {"No label": 0.7, "5C13": 0.3}),
    "GSSG_M0-M1-M4": ("GSSG", _c13_labels(5), {"No label": 0.6, "1C13": 0.1, "4C13": 0.3}),
    "NAD_13C15N": (
        "NAD",
        _grid_labels({"C13": 5, "N15": 3}),
        {"No label": 0.5, "1N15": 0.1, "5C13": 0.2, "5C13 3N15": 0.2},
    ),
    "ATP_13C2H": (
        "ATP",
        _grid_labels({"C13": 5, "H02": 2}),
        {"No label": 0.6, "1C13": 0.1, "5C13 2H02": 0.3},
    ),
}


def _setup(case):
    name, labels, mixture = CASES[case]
    molecule = _molecule(name)
    model = build_legacy_model(ISO, molecule, labels, resolution_correction=False)
    truth = np.array([mixture.get(lab, 0.0) for lab in labels])
    return molecule, labels, model, truth, _measured(molecule, labels, mixture)


def test_forward_model_is_complete():
    """The simulated channels of one species add up to P(all non-tracer atoms light)
    over the full label range (sanity check of the forward model)."""
    molecule = _molecule("NAD")
    labels = _c13_labels(21)
    total = _measured(molecule, labels, {"2C13": 1.0}).sum()
    ab = ISO.abundance
    p_rest = ab["H01"] ** 28 * ab["N14"] ** 7 * ab["O16"] ** 14 * ab["P31"] ** 2
    assert total == pytest.approx(p_rest, rel=1e-12)


@pytest.mark.parametrize("case", CASES)
def test_legacy_transition_bias_is_p_other_light(case):
    """Pins C1: legacy transition / exact transition == 1 / P(other atoms light)."""
    molecule, labels, model, _, _ = _setup(case)
    checked = 0
    for i, li in enumerate(labels):
        for j, lj in enumerate(labels):
            if model.transition[i, j] == 0:
                continue
            exact = _exact_channel(molecule, _counts(li), _counts(lj))
            ratio = model.transition[i, j] / exact
            assert ratio == pytest.approx(1 / _p_other_light(molecule, li, lj), rel=1e-12)
            assert ratio > 1.0  # always over-subtracts
            checked += 1
    assert checked > 0


@pytest.mark.parametrize("case", CASES)
def test_legacy_with_fixed_transition_recovers_mixture(case):
    """With the missing factor put back, the legacy loop is exact: C1 is the only error."""
    molecule, labels, model, truth, measured = _setup(case)
    fixed = model.transition.copy()
    for i, li in enumerate(labels):
        for j, lj in enumerate(labels):
            if fixed[i, j]:
                fixed[i, j] *= _p_other_light(molecule, li, lj)
    got = _sequential(model, measured, fixed, clip=False)
    np.testing.assert_allclose(got, truth, rtol=RTOL, atol=RTOL)


@pytest.mark.xfail(strict=True, reason="C1: legacy transitions omit P(other atoms light)")
@pytest.mark.parametrize("case", CASES)
def test_legacy_recovers_mixture_unclipped(case):
    _, _, model, truth, measured = _setup(case)
    got = _sequential(model, measured, model.transition, clip=False)
    np.testing.assert_allclose(got, truth, rtol=RTOL, atol=RTOL)


@pytest.mark.xfail(strict=True, reason="C1: legacy transitions omit P(other atoms light)")
@pytest.mark.parametrize("case", CASES)
def test_legacy_recovers_mixture(case):
    """The shipped LegacyModel.apply, with its clipping."""
    _, _, model, truth, measured = _setup(case)
    got = model.apply(measured[np.newaxis, :])[0]
    np.testing.assert_allclose(got, truth, rtol=RTOL, atol=RTOL)
