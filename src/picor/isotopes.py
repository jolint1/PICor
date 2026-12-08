"""Isotope table: masses, natural abundances and nominal mass shifts.

The table is read once per file (cached on path and modification time) and kept
as plain dicts and tuples, so no file is read and no pandas object is built
inside the correction loops.

The shipped `isotopes.csv` has no recorded source for its values. They look
like the NIST list (IUPAC representative compositions, Rosman & Taylor 1998);
TODO: confirm and cite in the README.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_ISOTOPES_FILE = Path(__file__).parent / "isotopes.csv"
REQUIRED_COLUMNS = ("element", "mass", "abundance", "isotope")
# Per-element abundances must add up to 1 within these limits.
ABUNDANCE_SUM_ERROR = 1e-3
ABUNDANCE_SUM_WARNING = 1e-6

_ELEMENT = re.compile(r"[A-Z][a-z]?")


class IsotopeFileError(ValueError):
    """The isotopes file is malformed."""


def element_of(isotope: str) -> str:
    """Return the element symbol of an isotope name, e.g. 'C' for 'C13'."""
    match = _ELEMENT.match(isotope)
    if match is None:
        raise ValueError(f"Not an isotope name: {isotope!r}")
    return match.group()


@dataclass(frozen=True, eq=False)
class IsotopeTable:
    """Isotope data of one isotopes file.

    Attributes
    ----------
    source : str
        File the table was read from.
    isotopes : tuple of str
        Isotope names in file order, e.g. ('H01', 'H02', 'C12', ...).
    element_isotopes : dict
        Element symbol -> isotope names of that element, in file order.
    lightest : dict
        Element symbol -> its isotope of lowest mass.
    mass : dict
        Isotope name -> exact mass (numpy float64).
    abundance : dict
        Isotope name -> natural abundance (numpy float64).
    shift : dict
        Isotope name -> nominal mass shift against the lightest isotope of
        its element, round(mass - lightest mass), e.g. 1 for 'C13'.
    """

    source: str
    isotopes: tuple[str, ...]
    element_isotopes: dict[str, tuple[str, ...]]
    lightest: dict[str, str]
    mass: dict[str, np.float64]
    abundance: dict[str, np.float64]
    shift: dict[str, int]

    @property
    def elements(self) -> frozenset[str]:
        """Elements present in the table."""
        return frozenset(self.element_isotopes)

    def heavy_isotopes(self, element: str) -> tuple[str, ...]:
        """Isotopes of an element other than its lightest, in file order."""
        light = self.lightest[element]
        return tuple(iso for iso in self.element_isotopes[element] if iso != light)


def load_isotopes(isotopes_file: str | Path | None = None) -> IsotopeTable:
    """Return the isotope table of a tab-separated isotopes file.

    Columns: element, mass, abundance, isotope. Without a file, the table
    shipped with PICor is used. Raises IsotopeFileError for a malformed file.
    """
    path = Path(isotopes_file) if isotopes_file else DEFAULT_ISOTOPES_FILE
    resolved = path.resolve()
    return _load_isotopes(str(resolved), resolved.stat().st_mtime_ns)


@lru_cache(maxsize=32)
def _load_isotopes(path: str, _mtime_ns: int) -> IsotopeTable:
    data = pd.read_csv(path, sep="\t")
    _validate(data, path)
    # Values stay numpy float64, as in PICor 1.2.1, so `picor.legacy` gives
    # bit-identical numbers.
    isotopes = tuple(data["isotope"])
    element_isotopes = {
        element: tuple(group["isotope"])
        for element, group in data.groupby("element", sort=False)
    }
    mass = dict(zip(isotopes, data["mass"].to_numpy(np.float64), strict=True))
    abundance = dict(zip(isotopes, data["abundance"].to_numpy(np.float64), strict=True))
    lightest = {
        element: min(members, key=mass.__getitem__)
        for element, members in element_isotopes.items()
    }
    shift = {
        isotope: int(np.round(mass[isotope] - mass[lightest[element]]))
        for element, members in element_isotopes.items()
        for isotope in members
    }
    return IsotopeTable(
        source=path,
        isotopes=isotopes,
        element_isotopes=element_isotopes,
        lightest=lightest,
        mass=mass,
        abundance=abundance,
        shift=shift,
    )


def _validate(data: pd.DataFrame, path: str) -> None:
    """Raise IsotopeFileError naming file, row and reason for a malformed table."""

    def fail(reason: str, row: int | None = None) -> None:
        where = f"{path}" if row is None else f"{path}, row {row}"
        raise IsotopeFileError(f"Isotopes file {where}: {reason}")

    missing = [col for col in REQUIRED_COLUMNS if col not in data.columns]
    if missing:
        fail(f"missing column(s) {', '.join(missing)} (tab-separated?)")
    if data.empty:
        fail("no isotopes")
    # Data rows are numbered as in the file: header = row 1.
    for index, row in data.iterrows():
        line = int(index) + 2
        for col in REQUIRED_COLUMNS:
            if pd.isna(row[col]) or str(row[col]).strip() == "":
                fail(f"empty {col}", line)
        element, isotope = str(row["element"]), str(row["isotope"])
        if _ELEMENT.fullmatch(element) is None:
            fail(f"not an element symbol: {element!r}", line)
        if not (isotope.startswith(element) and isotope[len(element) :].isdigit()):
            fail(f"isotope {isotope!r} is not element {element!r} + mass number", line)
        try:
            mass, abundance = float(row["mass"]), float(row["abundance"])
        except ValueError:
            fail("mass and abundance must be numbers", line)
        if not mass > 0:
            fail(f"mass must be positive, got {mass}", line)
        if not 0 <= abundance <= 1:
            fail(f"abundance must be between 0 and 1, got {abundance}", line)
    duplicated = data["isotope"][data["isotope"].duplicated()].unique()
    if len(duplicated):
        fail(f"isotope(s) listed more than once: {', '.join(map(str, duplicated))}")
    sums = data.astype({"abundance": float}).groupby("element")["abundance"].sum()
    for element, total in sums.items():
        deviation = abs(total - 1)
        message = f"abundances of {element} add up to {total:.6g}, not 1"
        if deviation > ABUNDANCE_SUM_ERROR:
            fail(message)
        if deviation > ABUNDANCE_SUM_WARNING:
            warnings.warn(f"Isotopes file {path}: {message}", stacklevel=4)
