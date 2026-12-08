"""Isotopologue correction using statistical distributions.

Functions:
    calc_isotopologue_correction: Correct DataFrame with measurements.

`calc_isotopologue_correction` runs the correction of `picor.model` (one
probability formula for every entry of K, see there) and `picor.solve`.
`correct_data` and `calc_transition_prob` are the original PICor 1.2.1
implementation, kept unchanged as the reference `picor.legacy` is tested
against; both go once the new code has replaced them everywhere.
"""
import logging
import os
import warnings
from pathlib import Path

import picor.isotope_probabilities as ip
import picor.resolution_correction as rc
from picor.formula import resolve_molecule
from picor.isotopes import load_isotopes
from picor.model import build_model

__author__ = "Jørn Dietze"
__copyright__ = "Jørn Dietze"
__license__ = "gpl3"

_logger = logging.getLogger(__name__)


def calc_isotopologue_correction(
    raw_data,
    molecule_name=None,
    molecules_file=None,
    molecule_formula=None,
    molecule_charge=None,
    subset=False,
    exclude_col=False,
    resolution_correction=None,
    mz_calibration=200,
    resolution=None,
    isotopes_file=None,
    logging_level="WARNING",
    *,
    correct_overlaps=None,
    clip=True,
    solver=None,
    purity=None,
):
    """Calculate isotopologue correction factor for molecule.

    Takes pandas DataFrame and calculates isotopologue correction
    for molecule in molecules file, returns DataFrame with corrected values.
    Column names are labels such as 'No label', '5C13' or '4C13 6H02 3N15';
    any heavy isotope of the isotopes file can be used.

    Labels of the same nominal mass (e.g. '2C13' and '1S34') must be resolved
    at the given resolution, otherwise a ValueError is raised: one peak cannot
    be corrected as two species. A column named 'A|B' holds such a peak once;
    its corrected value is the sum of A and B, and columns '<label> (lower)'
    and '<label> (upper)' give its range over every possible split (also for
    heavier columns that depend on the split).

    Parameters
    ----------
    raw_data : pandas.DataFrame
        DataFrame of integrated lowest peaks per species vs time
    molecule_name : str
        Molecule name as in molecules_file.
    molecules_file : str or Path
        tab-separated file with name, formula and charge as rows
        e.g. Suc C4H4O3 -1
    molecule_formula : str
        Chemical formula as string.
        No spaces or underscores allowed.
        E.g. "C3H7O1"
    molecule_charge : int
        Charge as signed integer
    subset : list of str or False, optional
        List of column names to use for calculation
    exclude_col : list of str, optional
        Columns to ignore in calculation
    resolution_correction : bool, optional
        Deprecated name of `correct_overlaps`.
    mz_calibration : float, optional
        mass-charge ratio of calibration point
    resolution : float, optional
        Resolution at `mz_calibration`. Default 60000 with `correct_overlaps`;
        in plain mode required when two labels share a nominal mass, to check
        that they are resolved.
    isotopes_file : Path or str, optional
        tab-separated file with element, mass, abundance and isotope as rows
        e.g. H 1.008 0.99 H01
    logging_level : str
        Logging is output to stderr
        Possible levels: "DEBUG", "INFO", "WARNING", "CRITICAL"
        Default level: "WARNING"
    correct_overlaps : bool, optional
        Also subtract isotopologues that are measured in a channel because
        they are too close in mass to be resolved, e.g. 2H02 in the 1C13 13C
        channel at low resolution (Orbitrap resolution model, see
        `resolution` and `mz_calibration`).
    clip : bool, optional
        Set a channel to 0 when a subtraction makes it negative (default, as
        PICor 1.2.1). False returns the exact solution, negatives included.
    solver : str, optional
        'substitution' (PICor 1.2.1, needs no tracer purity), 'exact'
        (numpy.linalg.solve) or 'nnls' (non-negative least squares). Default:
        'substitution' without purity; with purity 'nnls', or 'exact' if
        `clip` is False. See `picor.solve`.
    purity : dict, optional
        Tracer purity per labelled position, e.g. {'C13': 0.99} or
        {'S34': {'S34': 0.995, 'S32': 0.004, 'S33': 0.001}}. The corrected
        values are then the amounts of molecules whose labelled positions come
        from the tracer, whatever isotope these carry.

    Returns
    -------
    pandas.DataFrame
        Corrected data
    """
    logging.basicConfig(level=os.environ.get("LOGLEVEL", logging_level))
    dir_path = Path(__file__).parent
    if not isotopes_file:
        isotopes_file = dir_path / "isotopes.csv"
    if not molecules_file:
        molecules_file = dir_path / "metabolites.csv"
    if not subset:
        subset = list(raw_data.columns)
        if exclude_col:
            excluded = set(exclude_col)
            subset = [column for column in subset if column not in excluded]

    isotopes = load_isotopes(isotopes_file)
    molecule = resolve_molecule(
        isotopes, molecule_name, molecules_file, molecule_formula, molecule_charge
    )
    model = build_model(
        isotopes,
        molecule,
        list(subset),
        correct_overlaps=_overlap_option(correct_overlaps, resolution_correction),
        resolution=resolution,
        mz_calibration=mz_calibration,
        purity=purity,
    )
    for label1, label2 in model.direct_overlaps:
        warning = f"Direct overlap of Label: {label1} and Label: {label2}"
        warnings.warn(warning, stacklevel=2)
        _logger.warning(warning)
    _log_model(model)

    data = raw_data.fillna(0)
    columns = list(model.labels)
    values = data[columns].to_numpy(dtype="float64")
    corrected = model.apply(values, clip=clip, solver=solver)
    for k, column in enumerate(columns):
        data[column] = corrected[:, k]
    if model.merged_columns:
        low, high = model.apply_bounds(values, clip=clip, solver=solver)
        for k in model.split_dependent:
            data[f"{columns[k]} (lower)"] = low[:, k]
            data[f"{columns[k]} (upper)"] = high[:, k]
        _logger.info(
            "Merged channels %s: sums corrected with equal weights; range over "
            "all splits in the '(lower)' and '(upper)' columns",
            [columns[i] for i in model.merged_columns],
        )
    return data


def _overlap_option(correct_overlaps, resolution_correction):
    """Value of `correct_overlaps`, accepting the old name with a warning."""
    if resolution_correction is None:
        return bool(correct_overlaps)
    if correct_overlaps is not None:
        raise TypeError("Give correct_overlaps only, not also resolution_correction")
    warnings.warn(
        "resolution_correction is deprecated, use correct_overlaps",
        DeprecationWarning,
        stacklevel=3,
    )
    return bool(resolution_correction)


def _log_model(model):
    """Log correction factors and spill-over probabilities as PICor 1.2.1 did."""
    if not _logger.isEnabledFor(logging.INFO):
        return
    for position, i in enumerate(model.order):
        label1 = model.labels[i]
        _logger.info(f"Correction factor {label1}: {model.correction_factor[i]}")
        for j in model.order[position + 1 :]:
            if model.nominal_shift[j] <= model.nominal_shift[i]:
                continue
            _logger.info(
                f"Transition prob {label1} -> {model.labels[j]}: "
                f"{model.matrix[j, i]}"
            )


def correct_data(uncorrected_data, subset, res_corr_info):
    """Correct data based on labels in subset."""
    data = uncorrected_data.copy()
    for label1 in subset:
        corr = ip.calc_correction_factor(
            subset.molecule_info,
            label1,
        )
        assert corr >= 1, "Correction factor should be greater or equal 1"
        data[label1.as_string] = corr * data[label1.as_string]
        _logger.info(f"Correction factor {label1.as_string}: {corr}")
        for label2 in subset:
            if label1 >= label2:
                continue
            trans_prob = calc_transition_prob(label1, label2, res_corr_info)
            data[label2.as_string] = (
                data[label2.as_string] - trans_prob * data[label1.as_string]
            )
            # Ensure no negative values after correction
            data[label2.as_string] = data[label2.as_string].clip(lower=0)
            _logger.info(
                f"Transition prob {label1.as_string} -> {label2.as_string}: {trans_prob}"
            )
    return data


def calc_transition_prob(label1, label2, res_corr_info):
    """Calculate the probablity between two (un-)labelled isotopologues.

    Parameters
    ----------
    label1 : Label
        Type of isotopic label, e.g. Label("1N15")
    label2 : Label
        Type of isotopic label, e.g. Label("10C1301N15")
    res_corr_info : ResolutionCorrectionInfo
        Instance with resolution and mz calibration info.

    Returns
    -------
    float
        Transition probability
    """
    if label1 >= label2:
        return 0
    difference_labels = label2.subtract(label1)
    if res_corr_info.do_correction:
        trans_prob = rc.calc_indirect_overlap_prob(
            label1, label2, res_corr_info)
    else:  # Without resolution correction
        trans_prob = ip.calc_label_diff_prob(label1, difference_labels)
    return trans_prob
