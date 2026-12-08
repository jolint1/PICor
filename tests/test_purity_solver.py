"""Tracer purity and the general solvers (exact, nnls).

Expected values never come from picor.model. The forward model here is written
out from scratch:

* a species has n_X positions labelled with tracer X; each position carries
  isotope i with the purity probability v_X[i] (multinomial over positions);
* every other atom of the molecule is free and carries its natural isotopes;
* a fine-structure channel (plain mode) is the intensity of exactly its
  composition: realized tracer isotopes + natural heavy isotopes of the free
  atoms, all remaining atoms lightest (multinomial per element).

So a species with impure tracer also lands in lighter channels, K is not
triangular, and forward substitution cannot be used.
"""

from __future__ import annotations

import itertools
from math import comb, factorial

import numpy as np
import numpy.polynomial.polynomial as P
import pandas as pd
import pytest

from picor.formula import Molecule, parse_formula
from picor.isotope_correction import calc_isotopologue_correction
from picor.isotopes import element_of, load_isotopes
from picor.labels import parse_label
from picor.model import build_model
from tests.test_known_answer import CASES, FORMULAS, _c13_labels

ISO = load_isotopes()
AB = ISO.abundance
RTOL = 1e-10


def _molecule(name: str, charge: int = 1) -> Molecule:
    return Molecule(formula=tuple(parse_formula(FORMULAS[name]).items()), charge=charge)


def _light(element):
    return min(ISO.element_isotopes[element], key=lambda iso: ISO.mass[iso])


# --- Independent forward model --------------------------------------------------------


def _outcomes(n, vector):
    """Multinomial outcomes of n positions: [(counts per isotope, probability)]."""
    isos = list(vector)
    result = []
    for ks in itertools.product(range(n + 1), repeat=len(isos)):
        if sum(ks) != n:
            continue
        prob = factorial(n)
        for iso, k in zip(isos, ks):
            prob = prob / factorial(k) * vector[iso] ** k
        result.append((dict(zip(isos, ks)), prob))
    return result


def _channel_intensity(molecule, occupied, realized, channel):
    """P(exactly `channel` heavy isotopes) given occupied positions per element
    and the isotopes `realized` on them (counts per isotope, light included)."""
    prob = 1.0
    for element, n in molecule.formula:
        free = n - occupied.get(element, 0)
        light = _light(element)
        heavy = [i for i in ISO.element_isotopes[element] if i != light]
        need = {i: channel.get(i, 0) - realized.get(i, 0) for i in heavy}
        if any(k < 0 for k in need.values()) or sum(need.values()) > free:
            return 0.0
        rest = free - sum(need.values())
        p = factorial(free) / factorial(rest) * AB[light] ** rest
        for i, k in need.items():
            p = p / factorial(k) * AB[i] ** k
        prob *= p
    return prob


def _measured(molecule, labels, mixture, purity):
    """Channels of a mixture {species label: amount} with purity {tracer: vector}."""
    y = np.zeros(len(labels))
    for species_label, amount in mixture.items():
        species = dict(parse_label(species_label))
        occupied = {}
        for iso, n in species.items():
            occupied[element_of(iso)] = occupied.get(element_of(iso), 0) + n
        per_tracer = [
            _outcomes(n, purity.get(iso, {iso: 1.0})) for iso, n in species.items()
        ]
        for combo in itertools.product(*per_tracer):
            realized, p_real = {}, 1.0
            for counts, p in combo:
                p_real *= p
                for iso, k in counts.items():
                    realized[iso] = realized.get(iso, 0) + k
            for c, label in enumerate(labels):
                channel = dict(parse_label(label))
                y[c] += amount * p_real * _channel_intensity(
                    molecule, occupied, realized, channel
                )
    return y


def _vector(tracer, p):
    return {tracer: p, _light(element_of(tracer)): 1 - p}


# --- Hand values ----------------------------------------------------------------------


def test_hand_values_nad_one_impure_position():
    """NAD (C21), species 1C13, purity 0.99. rest = P(all H, N, O light).
    No label: 0.01 (position is 12C) * a12^20 (free C light) * rest.
    1C13:     0.99 * a12^20 * rest + 0.01 * 20 a13 a12^19 * rest."""
    nad = _molecule("NAD")
    rest = AB["H01"] ** 28 * AB["N14"] ** 7 * AB["O16"] ** 14
    a12, a13 = AB["C12"], AB["C13"]
    model = build_model(ISO, nad, ["No label", "1C13"], purity={"C13": 0.99})
    assert model.matrix[0, 1] == pytest.approx(0.01 * a12**20 * rest, rel=1e-13)
    assert model.matrix[1, 1] == pytest.approx(
        (0.99 * a12**20 + 0.01 * 20 * a13 * a12**19) * rest, rel=1e-13
    )
    assert not model.triangular


# --- Known-answer: plain mode ---------------------------------------------------------

PURITY_CASES = {
    "NAD_M0-M3_99": ("NAD", _c13_labels(6), {"No label": 0.5, "3C13": 0.5}, {"C13": 0.99}),
    "NAD_M0-M1-M5_95": (
        "NAD", _c13_labels(6), {"No label": 0.8, "1C13": 0.05, "5C13": 0.15}, {"C13": 0.95}
    ),
    "ATP_binomial_99": (
        "ATP", _c13_labels(10),
        {_c13_labels(10)[k]: comb(10, k) / 2**10 for k in range(11)}, {"C13": 0.99},
    ),
    "SAM_M0-M5_98": ("SAM", _c13_labels(6), {"No label": 0.7, "5C13": 0.3}, {"C13": 0.98}),
}


@pytest.mark.parametrize("case", PURITY_CASES)
@pytest.mark.parametrize("solver", ["exact", "nnls"])
def test_plain_with_purity_recovers_mixture(case, solver):
    name, labels, mixture, purity = PURITY_CASES[case]
    molecule = _molecule(name)
    vectors = {t: _vector(t, p) for t, p in purity.items()}
    measured = _measured(molecule, labels, mixture, vectors)
    truth = np.array([mixture.get(lab, 0.0) for lab in labels])
    model = build_model(ISO, molecule, labels, purity=purity)
    got = model.apply(measured[np.newaxis, :], clip=False, solver=solver)[0]
    np.testing.assert_allclose(got, truth, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("case", PURITY_CASES)
def test_purity_ignored_gives_wrong_answer(case):
    """Control: correcting impure data as if pure misses the truth (so the
    tests above test purity, not something that holds anyway)."""
    name, labels, mixture, purity = PURITY_CASES[case]
    molecule = _molecule(name)
    vectors = {t: _vector(t, p) for t, p in purity.items()}
    measured = _measured(molecule, labels, mixture, vectors)
    truth = np.array([mixture.get(lab, 0.0) for lab in labels])
    got = build_model(ISO, molecule, labels).apply(measured[np.newaxis, :], clip=False)[0]
    assert np.max(np.abs(got - truth)) > 1e-3


def test_dual_tracer_with_sulfur_certificate():
    """AcCoA, 13C (99 %) + 34S with a full certificate vector, resolved at 480k."""
    molecule = _molecule("AcCoA")
    labels = ["No label", "1C13", "2C13", "1S34", "1C13 1S34", "4C13", "2C13 1S34"]
    mixture = {"No label": 0.5, "2C13": 0.2, "1S34": 0.15, "2C13 1S34": 0.15}
    s34 = {"S34": 0.995, "S32": 0.004, "S33": 0.001}
    vectors = {"C13": _vector("C13", 0.99), "S34": s34}
    measured = _measured(molecule, labels, mixture, vectors)
    truth = np.array([mixture.get(lab, 0.0) for lab in labels])
    model = build_model(
        ISO, molecule, labels, resolution=480000, purity={"C13": 0.99, "S34": s34}
    )
    for solver in ("exact", "nnls"):
        got = model.apply(measured[np.newaxis, :], clip=False, solver=solver)[0]
        np.testing.assert_allclose(got, truth, rtol=1e-9, atol=1e-12)


# --- Known-answer: low resolution (nominal channels) ------------------------------------


def _nominal_spectrum_species(formula, s, p, length):
    """Nominal spectrum of a species with s tracer 13C positions of purity p:
    (p z + (1-p))^s * prod_e (natural per-atom polynomial)^free_e."""
    counts = parse_formula(formula)
    free = dict(counts, C=counts["C"] - s)
    spectrum = P.polypow(np.array([1 - p, p]), s)
    for element, n in free.items():
        per_atom = np.zeros(1 + max(ISO.shift[i] for i in ISO.element_isotopes[element]))
        for iso in ISO.element_isotopes[element]:
            per_atom[ISO.shift[iso]] += AB[iso]
        spectrum = P.polymul(spectrum, P.polypow(per_atom, n))[:length]
    return np.pad(spectrum, (0, max(0, length - len(spectrum))))


@pytest.mark.parametrize(
    "name, n, mixture, p",
    [
        ("NAD", 6, {0: 0.5, 3: 0.5}, 0.99),
        ("AcCoA", 8, {0: 0.6, 2: 0.1, 7: 0.3}, 0.97),
    ],
)
def test_low_resolution_with_purity_recovers_mixture(name, n, mixture, p):
    y = np.zeros(n + 1)
    for s, x in mixture.items():
        y += x * _nominal_spectrum_species(FORMULAS[name], s, p, n + 1)
    truth = np.array([mixture.get(k, 0.0) for k in range(n + 1)])
    model = build_model(
        ISO, _molecule(name), _c13_labels(n), True, resolution=1000, purity={"C13": p}
    )
    got = model.apply(y[np.newaxis, :], clip=False, solver="exact")[0]
    np.testing.assert_allclose(got, truth, rtol=1e-9, atol=1e-12)


# --- Solvers --------------------------------------------------------------------------


@pytest.mark.parametrize("case", CASES)
def test_exact_solver_equals_unclipped_substitution(case):
    """Without purity K is triangular: both solve the same system."""
    name, labels, _ = CASES[case]
    model = build_model(ISO, _molecule(name), labels, resolution=1e9)
    y = np.random.default_rng(3).uniform(0, 1000, (4, len(labels)))
    np.testing.assert_allclose(
        model.apply(y, solver="exact"), model.apply(y, clip=False), rtol=1e-9, atol=1e-9
    )


def test_nnls_is_non_negative_and_fits_at_least_as_well_as_clipping():
    """Noisy data with negative exact solutions: NNLS minimizes ||K x - y|| over
    x >= 0, so its residual is at most that of the clipped substitution."""
    model = build_model(ISO, _molecule("NAD"), _c13_labels(6))
    rng = np.random.default_rng(7)
    truth = np.array([0.8, 0.0, 0.0, 0.05, 0.0, 0.0, 0.15])
    y = (model.matrix @ truth)[np.newaxis, :] * (1 + 0.05 * rng.standard_normal((50, 7)))
    exact = model.apply(y, solver="exact")
    assert (exact < 0).any()  # the case clipping exists for
    nnls = model.apply(y, solver="nnls")
    clipped = model.apply(y, clip=True)
    assert (nnls >= 0).all()
    res_nnls = np.linalg.norm(nnls @ model.matrix.T - y, axis=1)
    res_clip = np.linalg.norm(clipped @ model.matrix.T - y, axis=1)
    assert np.all(res_nnls <= res_clip + 1e-12)
    nonneg = (exact >= 0).all(axis=1)
    np.testing.assert_allclose(nnls[nonneg], exact[nonneg], rtol=1e-8, atol=1e-12)


def test_substitution_refused_with_purity():
    model = build_model(ISO, _molecule("NAD"), _c13_labels(3), purity={"C13": 0.99})
    with pytest.raises(ValueError, match="triangular"):
        model.apply(np.ones((1, 4)), solver="substitution")


def test_default_solver():
    pure = build_model(ISO, _molecule("NAD"), _c13_labels(3))
    impure = build_model(ISO, _molecule("NAD"), _c13_labels(3), purity={"C13": 0.99})
    assert pure.resolve_solver(None) == "substitution"
    assert impure.resolve_solver(None, clip=True) == "nnls"
    assert impure.resolve_solver(None, clip=False) == "exact"


@pytest.mark.parametrize(
    "purity, message",
    [
        ({"C13": 1.2}, r"not in \[0, 1\]"),
        ({"C12": 0.99}, "lightest"),
        ({"S34": {"S34": 0.9, "S32": 0.05}}, "sum to"),
        ({"S34": {"S34": 0.99, "C12": 0.01}}, "not an isotope of S"),
        ({"X13": 0.99}, "not in isotopes file"),
    ],
)
def test_purity_input_checked(purity, message):
    with pytest.raises(ValueError, match=message):
        build_model(ISO, _molecule("AcCoA"), _c13_labels(2), purity=purity)


def test_calc_with_purity():
    molecule = _molecule("NAD")
    labels = _c13_labels(6)
    mixture = {"No label": 0.5, "3C13": 0.5}
    y = _measured(molecule, labels, mixture, {"C13": _vector("C13", 0.99)})
    out = calc_isotopologue_correction(
        pd.DataFrame([y], columns=labels), "NAD", purity={"C13": 0.99}
    )
    truth = [mixture.get(lab, 0.0) for lab in labels]
    np.testing.assert_allclose(out[labels].to_numpy()[0], truth, rtol=1e-8, atol=1e-12)
