"""Isotopologue correction using statistical distributions.

Read raw data as csv or excel file and correct for natural abundance.

Usage:
    picor FILE MOLECULE [-o OUTFILE]
                        [-s COL]...
                        [-x EXCOL]...
                        [--isotopes-file IFILE]
                        [--molecules-file MFILE]
                        [--resolution RES]
                        [--mz-calibration MZ]
                        [--purity ISO=P]...
                        [--solver SOLVER]
                        [-v | -vv]
    picor FILE MOLECULE --res-correction
                        [--mz-calibration MZ]
                        [--isotopes-file IFILE]
                        [-o OUTFILE]
                        [-s COL]...
                        [-x EXCOL]...
                        [--resolution RES]
                        [--molecules-file MFILE]
                        [--purity ISO=P]...
                        [--solver SOLVER]
                        [-v | -vv]
    picor (-h | --help)
    picor --version

Arguments:
    FILE       Path to excel or csv file (xlsx or csv)
    MOLECULE   Name as in molecules-file

Options:
  -o --output OUTFILE       Output file path (csv format)
  -r --res-correction       Perform resolution correction
  --resolution RES          Resolution of measurement at the calibration m/z
                            (default 60000 with -r; without -r needed when
                            two labels have the same nominal mass)
  --mz-calibration MZ       Mass-charge of calibration point [default: 200]
  --purity ISO=P            Tracer purity per labelled position, e.g. C13=0.99;
                            can be used multiple times (rest = lightest isotope)
  --solver SOLVER           substitution, exact or nnls (default: substitution
                            without purity, nnls with purity)
  -s --subset COL           Column for calculation; can be used multiple times
  -x --exclude-col EXCOL    Column to ignore; can be used multiple times
  --molecules-file MFILE    Path to tab-separated molecules file
                            Name, formula and charge as rows; e.g. Suc C4H4O3 -1
  --isotopes-file IFILE     Path to tab-separated isotope file
                            Element, mass, abundance and isotope as rows
                            E.g. H 1.008 0.99 H01
  -v --verbose              Display more info like intermediate correction factors
                            (multiple increase verbosity, up to 2)
                            Prints to stderr
  -h --help                 Show this screen.
  --version                 Show version.

"""
import logging
from pathlib import Path
import sys
from importlib.metadata import version

from docopt import docopt
import pandas as pd

import picor

__author__ = "Jørn Dietze"
__copyright__ = "Jørn Dietze"
__license__ = "gpl3"

_logger = logging.getLogger(__name__)


def cli(arguments):
    """Run isotope correction with CLI interface."""
    infile = Path(arguments["FILE"])
    outfile = arguments["--output"]
    if infile.suffix == ".xlsx":
        raw_data = pd.read_excel(infile, index_col=0, engine="openpyxl")
    elif infile.suffix == ".csv":
        raw_data = pd.read_csv(infile, index_col=0)
    else:
        raise ValueError("FILE can be either '.csv' or '.xlsx' file type")
    if arguments["--verbose"] == 0:
        logging_level = "WARNING"
    elif arguments["--verbose"] == 1:
        logging_level = "INFO"
    else:
        logging_level = "DEBUG"
    corr_data = picor.calc_isotopologue_correction(
        raw_data,
        arguments["MOLECULE"],
        subset=arguments["--subset"],
        exclude_col=arguments["--exclude-col"],
        correct_overlaps=arguments["--res-correction"],
        mz_calibration=float(arguments["--mz-calibration"]),
        resolution=(
            float(arguments["--resolution"]) if arguments["--resolution"] else None
        ),
        isotopes_file=arguments["--isotopes-file"],
        molecules_file=arguments["--molecules-file"],
        logging_level=logging_level,
        solver=arguments["--solver"],
        purity=_parse_purity(arguments["--purity"]),
    )
    if outfile:
        corr_data.to_csv(outfile)
    print(corr_data)


def _parse_purity(items):
    """['C13=0.99', ...] -> {'C13': 0.99, ...}; None when empty."""
    purity = {}
    for item in items or ():
        isotope, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"--purity {item!r}: use ISOTOPE=PURITY, e.g. C13=0.99")
        purity[isotope.strip()] = float(value)
    return purity or None


def main():
    """Serve as entry point for CLI."""
    package_version = version("picor")
    arguments = docopt(__doc__, version=package_version)
    _logger.info("arguments = {arguments}")
    sys.exit(cli(arguments))


if __name__ == "__main__":
    main()
