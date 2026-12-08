"""Molecular formulas and the molecules file."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pandas as pd

from picor.isotopes import IsotopeTable

DEFAULT_MOLECULES_FILE = Path(__file__).parent / "metabolites.csv"

_FORMULA = re.compile(r"([A-Z][a-z]?)(\d*)")
_WHOLE_FORMULA = re.compile(r"(?:[A-Z][a-z]?\d*)+")


def parse_formula(string: str) -> dict[str, int]:
    """Parse a formula such as 'C3H7O1' into {'C': 3, 'H': 7, 'O': 1}.

    A missing count means 1. Raises ValueError for anything else in the
    string (spaces, charges, brackets) and for an element written twice
    (PICor 1.2.1 silently kept the last count of 'C2H4C3').
    """
    if not isinstance(string, str) or _WHOLE_FORMULA.fullmatch(string) is None:
        raise ValueError(
            f"Malformed formula {string!r}: use element symbols and counts only, "
            "e.g. 'C3H7O1'"
        )
    counts: dict[str, int] = {}
    for elem, num in _FORMULA.findall(string):
        if elem in counts:
            raise ValueError(f"Element {elem} written twice in formula {string!r}")
        counts[elem] = int(num) if num != "" else 1
    return counts


@dataclass(frozen=True)
class Molecule:
    """Formula and charge of the measured molecule.

    `formula` keeps the element order of the formula string, since PICor 1.2.1
    multiplies per-element probabilities in that order.
    """

    formula: tuple[tuple[str, int], ...]
    charge: int
    name: str | None = None

    @property
    def counts(self) -> dict[str, int]:
        """Element -> number of atoms."""
        return dict(self.formula)


def load_molecules(molecules_file: str | Path | None = None) -> pd.DataFrame:
    """Return the molecules file as a table with columns name, formula, charge."""
    path = Path(molecules_file) if molecules_file else DEFAULT_MOLECULES_FILE
    resolved = path.resolve()
    return _load_molecules(str(resolved), resolved.stat().st_mtime_ns).copy()


@lru_cache(maxsize=32)
def _load_molecules(path: str, _mtime_ns: int) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", na_filter=False, dtype=str)


def resolve_molecule(
    isotopes: IsotopeTable,
    molecule_name: str | None = None,
    molecules_file: str | Path | None = None,
    molecule_formula: str | None = None,
    molecule_charge: int | None = None,
) -> Molecule:
    """Return the molecule given either by name (and file) or by formula and charge.

    The accepted combinations are those of PICor 1.2.1: a name with a
    molecules file and no formula, or a formula with a non-zero charge and no
    name. A name listed more than once is accepted when all its entries agree.
    """
    if molecule_name and molecules_file and not molecule_formula:
        formula, charge = _lookup(molecule_name, molecules_file)
    elif molecule_formula and molecule_charge and not molecule_name:
        formula, charge = molecule_formula, int(molecule_charge)
    else:
        raise ValueError(
            "Either molecule name and file or molecule formula and charge "
            "have to be specified"
        )
    counts = parse_formula(formula)
    unknown = [elem for elem in counts if elem not in isotopes.elements]
    if unknown:
        raise ValueError(f"Unknown element in molecule: {', '.join(unknown)}")
    return Molecule(formula=tuple(counts.items()), charge=charge, name=molecule_name)


def _lookup(molecule_name: str, molecules_file: str | Path) -> tuple[str, int]:
    table = load_molecules(molecules_file)
    rows = table[table["name"] == molecule_name]
    if rows.empty:
        raise KeyError(
            f"Molecule '{molecule_name}' couldn't be found in molecules file"
        )
    entries = {(row.formula, row.charge) for row in rows.itertuples()}
    if len(entries) > 1:
        raise ValueError(
            f"Molecule '{molecule_name}' is listed with different formulas or "
            f"charges in {molecules_file}: {sorted(entries)}"
        )
    formula, charge = entries.pop()
    try:
        value = float(charge)
        if not value.is_integer():
            raise ValueError(charge)
        return formula, int(value)
    except ValueError as exc:
        raise ValueError(
            f"Charge of molecule '{molecule_name}' missing or malformed in "
            f"{molecules_file}: {charge!r}"
        ) from exc
