"""Isotopologue labels such as 'No label', '1C13' or 'NAD:4C13 6H02 3N15'.

A label is kept as an ordered tuple of (isotope, count) pairs with zero
counts left out. The order is the order in the label string; PICor 1.2.1
depends on it in a few places (see `picor.legacy`).
"""

from __future__ import annotations

import re

from picor.formula import Molecule
from picor.isotopes import IsotopeTable, element_of

LabelItems = tuple[tuple[str, int], ...]

_LABEL = re.compile(r"(\d*)([A-Z][a-z]?\d\d)")


def parse_label(string: str) -> LabelItems:
    """Parse a label string into ((isotope, count), ...).

    'No label' (any case) is the empty label. A prefix before one colon is
    ignored ('NAD:2C13'); spaces and underscores between isotopes are allowed.
    A missing count means 1; a count of 0 is left out.
    """
    if not isinstance(string, str):
        raise TypeError("label must be string")
    if string.count(":") > 1:
        raise ValueError("only one colon allowed in label to separate prefix")
    string = string.split(":")[-1]
    if string == "":
        raise ValueError(
            "Empty string as label not allowed.\n"
            "Use 'No label' instead or specify label."
        )
    if string.lower() == "no label":
        return ()
    label: dict[str, int] = {}
    for num, isotope in _LABEL.findall(string):
        if num == "":
            label[isotope] = 1
        elif int(num) > 0:
            label[isotope] = int(num)
    return tuple(label.items())


def check_label(items: LabelItems, molecule: Molecule, isotopes: IsotopeTable) -> None:
    """Raise ValueError when a label cannot exist for this molecule.

    As in PICor 1.2.1 the count of each isotope is compared with the number of
    atoms of its element on its own (not the sum over isotopes of one element).
    """
    for isotope, _ in items:
        if isotope not in isotopes.mass:
            raise ValueError(f"Label atom {isotope} not in isotopes file")
    counts = molecule.counts
    for isotope, count in items:
        element = element_of(isotope)
        if element not in counts:
            raise ValueError("Label contains atoms not in molecule.")
        if count > counts[element]:
            raise ValueError("Too many atoms in label.")


def nominal_shift(items: LabelItems, isotopes: IsotopeTable) -> int:
    """Nominal mass shift of a label, e.g. 4 for '2C13 2H02'."""
    return sum(count * isotopes.shift[isotope] for isotope, count in items)
