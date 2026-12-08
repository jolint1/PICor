"""The port in picor.legacy gives the numbers of the original PICor 1.2.1 code.

The original modules (isotope_probabilities, resolution_correction and
isotope_correction.correct_data) are the reference. For random label sets of
several molecules, isotope files and resolutions the test compares the
correction factors, every transition probability and the corrected values.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import picor
import picor.isotope_correction as ic
import picor.isotope_probabilities as ip
import picor.resolution_correction as rc
from picor.formula import resolve_molecule
from picor.isotopes import load_isotopes
from picor.legacy import build_legacy_model

PACKAGE = Path(picor.__file__).parent
DEFAULT_ISOTOPES = PACKAGE / "isotopes.csv"
DEFAULT_MOLECULES = PACKAGE / "metabolites.csv"
TEST_ISOTOPES_NO_O17 = Path("tests/test_isotopes2.csv")
TEST_MOLECULES = Path("tests/test_metabolites.csv")

RTOL = 1e-12


def _label_string(rng, counts, tracers):
    parts = [f"{n}{iso}" for iso, n in zip(tracers, counts, strict=True) if n]
    rng.shuffle(parts)
    return " ".join(parts) if parts else "No label"


def _random_labels(rng, max_counts, n_labels):
    tracers = list(max_counts)
    labels = {"No label"}
    while len(labels) < n_labels:
        counts = [int(rng.integers(0, max_counts[t] + 1)) for t in tracers]
        labels.add(_label_string(rng, counts, tracers))
    labels = sorted(labels)
    rng.shuffle(labels)
    return labels


def _cases():
    rng = np.random.default_rng(20261106)
    plain = [
        ("NAD", DEFAULT_MOLECULES, DEFAULT_ISOTOPES, {"C13": 21, "N15": 7}),
        ("ATP", DEFAULT_MOLECULES, DEFAULT_ISOTOPES, {"C13": 10, "N15": 5, "O18": 3}),
        ("SAM", DEFAULT_MOLECULES, DEFAULT_ISOTOPES, {"C13": 15, "H02": 4, "S34": 1}),
        ("Pantothenic_acid", DEFAULT_MOLECULES, DEFAULT_ISOTOPES, {"C13": 9, "H02": 6}),
        (
            "K(ac)QLATK(ac)AAR",
            DEFAULT_MOLECULES,
            DEFAULT_ISOTOPES,
            {"C13": 12, "N15": 6},
        ),
        (
            "Test1",
            TEST_MOLECULES,
            TEST_ISOTOPES_NO_O17,
            {"C13": 21, "N15": 7, "H02": 3},
        ),
        # Two isotopes of one element in a label (a case PICor 1.2.1 counts oddly).
        ("ATP", DEFAULT_MOLECULES, DEFAULT_ISOTOPES, {"O18": 3, "O17": 2, "C13": 4}),
    ]
    cases = []
    for molecule, molecules, isotopes, max_counts in plain:
        for _ in range(4):
            n_labels = int(rng.integers(3, 16))
            labels = _random_labels(rng, max_counts, n_labels)
            cases.append((molecule, molecules, isotopes, labels, False, 60000.0))
    # Resolution correction: slow in the original code, so fewer and smaller sets
    # of molecules without sulfur (whose many isotopes make the original enumerate
    # millions of combinations).
    resolved = [
        ("NAD", DEFAULT_MOLECULES, DEFAULT_ISOTOPES, {"C13": 6, "N15": 3, "H02": 2}),
        ("Test1", TEST_MOLECULES, TEST_ISOTOPES_NO_O17, {"C13": 5, "N15": 2, "H02": 2}),
        ("Pantothenic_acid", DEFAULT_MOLECULES, DEFAULT_ISOTOPES, {"C13": 4, "H02": 3}),
        # ADP, not AMP: AMP is listed twice in metabolites.csv, which makes the
        # original code fail with a TypeError.
        ("ADP", DEFAULT_MOLECULES, DEFAULT_ISOTOPES, {"O18": 2, "O17": 1, "C13": 2}),
    ]
    for molecule, molecules, isotopes, max_counts in resolved:
        for resolution in (15000.0, 60000.0, 240000.0):
            labels = _random_labels(rng, max_counts, int(rng.integers(3, 7)))
            cases.append((molecule, molecules, isotopes, labels, True, resolution))
    return cases


CASES = _cases()


def _ids():
    return [
        f"{c[0]}-{'res' if c[4] else 'plain'}-{int(c[5])}-{len(c[3])}labels-{k}"
        for k, c in enumerate(CASES)
    ]


def _random_values(rng, n_samples, n_labels):
    """Uniform intensities with some zeros and NaN, so that clipping happens."""
    values = rng.uniform(0, 1000, (n_samples, n_labels))
    values[rng.random(values.shape) < 0.15] = 0
    values[rng.random(values.shape) < 0.05] = np.nan
    return values


@pytest.mark.parametrize("case", CASES, ids=_ids())
def test_port_matches_original(case):
    molecule_name, molecules_file, isotopes_file, labels, res_corr, resolution = case
    mz_calibration = 200.0

    molecule_info = ip.MoleculeInfo.get_molecule_info(
        molecule_name=molecule_name,
        molecules_file=molecules_file,
        isotopes_file=isotopes_file,
    )
    label_tuple = ip.LabelTuple(labels, molecule_info)
    res_info = rc.ResolutionCorrectionInfo(
        res_corr, resolution, mz_calibration, molecule_info
    )

    isotopes = load_isotopes(isotopes_file)
    molecule = resolve_molecule(isotopes, molecule_name, molecules_file)
    model = build_legacy_model(
        isotopes, molecule, labels, res_corr, resolution, mz_calibration
    )
    index = {label: k for k, label in enumerate(model.labels)}

    for label in label_tuple:
        expected = ip.calc_correction_factor(molecule_info, label)
        got = model.correction_factor[index[label.as_string]]
        assert got == pytest.approx(expected, rel=RTOL), label.as_string

    for label1 in label_tuple:
        for label2 in label_tuple:
            if label1 >= label2:
                continue
            expected = ic.calc_transition_prob(label1, label2, res_info)
            got = model.transition[index[label1.as_string], index[label2.as_string]]
            assert got == pytest.approx(expected, rel=RTOL, abs=1e-300), (
                label1.as_string,
                label2.as_string,
            )

    if res_corr:
        expected_overlaps = [
            (a.as_string, b.as_string)
            for a in label_tuple
            for b in label_tuple
            if a is not b and rc.is_isotologue_overlap(a, b, res_info)
        ]
        assert sorted(model.direct_overlaps) == sorted(expected_overlaps)

    rng = np.random.default_rng(len(labels))
    raw = pd.DataFrame(_random_values(rng, 12, len(labels)), columns=labels)
    expected = ic.correct_data(raw.fillna(0), label_tuple, res_info)[labels].to_numpy()
    got = model.apply(raw.fillna(0)[labels].to_numpy())
    scale = np.nanmax(np.abs(expected))
    np.testing.assert_allclose(got, expected, rtol=RTOL, atol=RTOL * scale)


@pytest.mark.parametrize(
    "data_file, corrected_file, resolution_correction",
    [
        ("test_dataset.csv", "test_dataset_corrected.csv", False),
        ("test_dataset_resolution.csv", "test_dataset_resolution_corrected.csv", True),
    ],
)
def test_published_reference_results(data_file, corrected_file, resolution_correction):
    """The reference results shipped with PICor 1.2.1, to 1e-12."""
    data = pd.read_csv(Path("tests") / data_file, index_col=0)
    data = data.drop(columns=["dummy column int", "dummy column str"])
    result = picor.calc_isotopologue_correction(
        data,
        "Test1",
        molecules_file=TEST_MOLECULES,
        isotopes_file=Path("tests/test_isotopes.csv"),
        resolution_correction=resolution_correction,
    )
    expected = pd.read_csv(Path("tests") / corrected_file, index_col=0)
    pd.testing.assert_frame_equal(result, expected, check_exact=False, rtol=RTOL)
