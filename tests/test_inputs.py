"""Input checks: isotopes file, formulas, the deprecated `resolution_correction`."""

from __future__ import annotations

import warnings

import pandas as pd
import pytest

from picor.formula import parse_formula
from picor.isotope_correction import calc_isotopologue_correction
from picor.isotopes import IsotopeFileError, load_isotopes

GOOD = (
    "element\tmass\tabundance\tisotope\n"
    "C\t12\t0.9893\tC12\n"
    "C\t13.003354835\t0.0107\tC13\n"
    "H\t1.0078250322\t0.999885\tH01\n"
    "H\t2.0141017781\t0.000115\tH02\n"
)


def _write(tmp_path, text):
    path = tmp_path / "isotopes.csv"
    path.write_text(text)
    return path


def test_good_file_loads(tmp_path):
    table = load_isotopes(_write(tmp_path, GOOD))
    assert table.lightest == {"C": "C12", "H": "H01"}
    assert table.shift["C13"] == 1


def test_lightest_by_mass_not_name(tmp_path):
    """Mo: 'Mo100' sorts before 'Mo92' by name; the lightest is Mo92."""
    text = (
        "element\tmass\tabundance\tisotope\n"
        "Mo\t99.907\t0.0974\tMo100\n"
        "Mo\t91.907\t0.9026\tMo92\n"
    )
    table = load_isotopes(_write(tmp_path, text))
    assert table.lightest["Mo"] == "Mo92"
    assert table.shift["Mo100"] == 8


@pytest.mark.parametrize(
    "text, reason",
    [
        (GOOD.replace("isotope\n", "iso\n", 1), "missing column"),
        (GOOD.replace("0.0107", ""), "empty abundance"),
        (GOOD.replace("H02\n", "H01\n"), "listed more than once"),
        (
            GOOD.replace(
                "C\t13.003354835\t0.0107\tC13", "C\t13.003354835\t0.0107\tN13"
            ),
            "not element",
        ),
        (GOOD.replace("0.9893", "1.9893"), "between 0 and 1"),
        (GOOD.replace("13.003354835", "-13"), "mass must be positive"),
        (GOOD.replace("0.9893", "0.9"), "add up to"),
        (GOOD.replace("0.0107", "abc"), "must be numbers"),
    ],
)
def test_malformed_file(tmp_path, text, reason):
    with pytest.raises(IsotopeFileError, match=reason):
        load_isotopes(_write(tmp_path, text))


def test_abundance_sum_slightly_off_warns(tmp_path):
    with pytest.warns(UserWarning, match="add up to"):
        load_isotopes(_write(tmp_path, GOOD.replace("0.9893", "0.98935")))


def test_error_names_row(tmp_path):
    with pytest.raises(IsotopeFileError, match="row 3"):
        load_isotopes(_write(tmp_path, GOOD.replace("13.003354835", "-13")))


@pytest.mark.parametrize("formula", ["C2H4C3", "C3 H7", "C3H7+", "", "c3h7"])
def test_malformed_formula(formula):
    with pytest.raises(ValueError):
        parse_formula(formula)


def test_formula_without_counts():
    assert parse_formula("CH4NO") == {"C": 1, "H": 4, "N": 1, "O": 1}


DATA = pd.DataFrame({"No label": [100.0], "1C13": [30.0]})


def test_resolution_correction_is_deprecated_alias():
    with pytest.warns(DeprecationWarning, match="correct_overlaps"):
        old = calc_isotopologue_correction(DATA, "NAD", resolution_correction=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        new = calc_isotopologue_correction(DATA, "NAD", correct_overlaps=True)
    pd.testing.assert_frame_equal(old, new)


def test_both_overlap_names_rejected():
    with pytest.raises(TypeError):
        calc_isotopologue_correction(
            DATA, "NAD", resolution_correction=True, correct_overlaps=True
        )


def test_clip_false_keeps_negative():
    data = pd.DataFrame({"No label": [100.0], "1C13": [0.0]})
    clipped = calc_isotopologue_correction(data, "NAD")
    exact = calc_isotopologue_correction(data, "NAD", clip=False)
    assert clipped["1C13"].iloc[0] == 0
    assert exact["1C13"].iloc[0] < 0
