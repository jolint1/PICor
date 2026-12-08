"""The correction model: which fraction of each labelled species lands in each channel.

Terms
-----
species
    A molecule with a given tracer composition, e.g. '3C13' = three 13C atoms
    from the tracer, every other atom still free to be any isotope.
channel
    A measured column, named by the composition it is meant to measure. Its
    value is the intensity of that composition with every other atom at its
    lightest isotope (plus, with `correct_overlaps`, every composition close
    enough in mass to be measured together with it).
free atoms
    The atoms of a species that are not tracer-labelled: per element, its
    count in the formula minus the tracer atoms of that element.

The measured channels are y = K x, with x the true amount of each species and
K[j, i] the probability that species i is measured in channel j. Every entry
of K comes from one formula, `gain_probability`: the probability that the
free atoms of a species carry exactly a given set of heavy isotopes and all
other free atoms are the lightest isotope of their element.

* K[i, i] = gain_probability(species i, nothing)
* plain mode: K[j, i] = gain_probability(species i, channel j - species i),
  if channel j contains species i, else 0
* with `correct_overlaps`: K[j, i] = sum of gain_probability(species i, c)
  over all heavy sets c of the right nominal mass whose exact mass lies within
  the resolvable mass difference of channel j (see `picor.resolution`)

Since heavy isotopes only add mass, K is lower triangular in order of nominal
mass and `picor.solve` can solve it from light to heavy.

PICor 1.2.1 (`picor.legacy`) computed the diagonal and the off-diagonal
entries with two different functions and left the factor for the elements
outside the label difference out of the second (finding C1, fixed in 1.2.2).

Labels of the same nominal mass
-------------------------------
Two labels of the same nominal mass (e.g. 2C13 and 1S34) are only two
channels if the instrument resolves them. If their exact masses lie closer
than the resolvable mass difference, they are one peak, and correcting them as
two species gives meaningless values (the same intensity counted twice, or an
arbitrary split). `build_model` refuses such label sets. It needs a resolution
for the check, also in plain mode.

A merged channel 'A|B' is one column holding the single peak of compositions
A and B. Its species is the sum of both; how that sum splits is unknown. The
correction uses equal weights for the merged species' own probabilities;
`CorrectionModel.apply_bounds` gives the range over every possible split (the
extremes are at the pure alternatives, see there).
"""

from __future__ import annotations

import itertools
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from math import comb

import numpy as np

from picor.formula import Molecule
from picor.isotopes import IsotopeTable, element_of
from picor.labels import LabelItems, parse_label
from picor.resolution import gain_distribution, min_mass_difference
from picor.solve import SOLVERS, solve

_logger = logging.getLogger(__name__)

Composition = Mapping[str, int]  # heavy isotope -> count

# Resolution used with `correct_overlaps` when none is given (PICor 1.2.1 default).
DEFAULT_RESOLUTION = 60000.0


# --- The science: two functions ------------------------------------------------


def free_atoms(molecule: Molecule, species: Composition) -> dict[str, int]:
    """Element -> number of atoms of the species not taken by its tracer label."""
    free = dict(molecule.formula)
    for isotope, n in species.items():
        free[element_of(isotope)] -= n
    return free


def gain_probability(
    free: Mapping[str, int], gained: Composition, isotopes: IsotopeTable
) -> float:
    """P(the free atoms carry exactly `gained` heavy isotopes, all others lightest).

    Per element with n free atoms, of which k_1, k_2, ... become heavy isotopes
    1, 2, ... and the rest the lightest isotope:

        n! / (k_1! k_2! ... (n - k)!) * a_1^k_1 * a_2^k_2 * ... * a_light^(n - k)

    multiplied over *all* elements of the molecule, those without a gain too
    (k = 0 leaves a_light^n).
    """
    abundance = isotopes.abundance
    prob = 1.0
    for element, n in free.items():
        remaining = n
        for isotope, k in gained.items():
            if element_of(isotope) != element:
                continue
            if k > remaining:
                return 0.0
            prob *= comb(remaining, k) * float(abundance[isotope]) ** k
            remaining -= k
        prob *= float(abundance[isotopes.lightest[element]]) ** remaining
    return prob


# --- Building K ------------------------------------------------------------------


@dataclass(frozen=True)
class CorrectionModel:
    """Correction of one molecule and label set, ready to apply to measurements.

    Attributes
    ----------
    labels : tuple of str
        Label strings (column names), in the order given.
    order : tuple of int
        Indices into `labels` sorted by nominal mass (stable).
    nominal_shift : numpy.ndarray
        Nominal mass shift per label.
    matrix : numpy.ndarray
        K: matrix[j, i] = probability that species i is measured in channel j.
    correct_overlaps : bool
        Whether channels collect all compositions within the mass window.
    direct_overlaps : tuple of (str, str)
        Label pairs of different nominal mass closer than the resolvable mass
        difference (only filled with `correct_overlaps`; pairs of the same
        nominal mass are refused instead).
    merged_columns : dict of int -> numpy.ndarray
        For each merged channel 'A|B|...' (index into `labels`): the column of
        K for each alternative on its own, shape (alternatives, labels).
        `matrix` holds their mean (equal weights).
    """

    labels: tuple[str, ...]
    order: tuple[int, ...]
    nominal_shift: np.ndarray
    matrix: np.ndarray
    correct_overlaps: bool
    direct_overlaps: tuple[tuple[str, str], ...]
    merged_columns: Mapping[int, np.ndarray] = field(default_factory=dict)

    @property
    def correction_factor(self) -> np.ndarray:
        """1 / K[i, i]: 1 / P(all free atoms of species i are light)."""
        return 1 / np.diag(self.matrix)

    @property
    def split_dependent(self) -> tuple[int, ...]:
        """Channels whose corrected value depends on how merged peaks split.

        A merged channel itself, and every heavier channel that receives
        spill-over from a channel already in the set.
        """
        dependent: set[int] = set(self.merged_columns)
        for j in self.order:
            if j in dependent:
                continue
            for i in dependent:
                if self.nominal_shift[i] >= self.nominal_shift[j]:
                    continue
                columns = self.merged_columns.get(i, self.matrix[np.newaxis, :, i])
                if np.any(columns[:, j] != 0):
                    dependent.add(j)
                    break
        return tuple(k for k in range(len(self.labels)) if k in dependent)

    @property
    def triangular(self) -> bool:
        """True when no species lands in a lighter or equally heavy other channel
        (always without tracer purity); forward substitution needs this."""
        n = len(self.labels)
        for i in range(n):
            for j in range(n):
                if j != i and self.nominal_shift[j] <= self.nominal_shift[i]:
                    if self.matrix[j, i] != 0:
                        return False
        return True

    def resolve_solver(self, solver: str | None, clip: bool = True) -> str:
        """The solver `apply` uses: given, or 'substitution' for a triangular K
        and otherwise 'nnls' (with `clip`) or 'exact' (without)."""
        if solver is None:
            if self.triangular:
                return "substitution"
            return "nnls" if clip else "exact"
        if solver not in SOLVERS:
            raise ValueError(f"Unknown solver {solver!r}; use one of {SOLVERS}")
        if solver == "substitution" and not self.triangular:
            raise ValueError(
                "Forward substitution needs a triangular correction matrix; with "
                "tracer purity use solver 'exact' or 'nnls'"
            )
        return solver

    def apply(
        self, values: np.ndarray, clip: bool = True, solver: str | None = None
    ) -> np.ndarray:
        """Correct measured values (samples x labels, in `labels` order).

        See `picor.solve` for the solvers and `resolve_solver` for the
        default. With 'substitution' and `clip`, each channel is set to 0
        when a subtraction makes it negative, as in PICor 1.2.1.
        """
        return solve(
            self.matrix, values, self.order, self.nominal_shift,
            self.resolve_solver(solver, clip), clip=clip,
        )

    def apply_bounds(
        self, values: np.ndarray, clip: bool = True, solver: str | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Lowest and highest corrected values over every split of merged peaks.

        A split only changes the K column of its merged species, linearly in
        the weights. The solution of y = K x is then a ratio of two linear
        functions of each weight, which is monotonic, so the extremes are at
        the pure alternatives; all their combinations are tried. Exact for the
        exact solution (solver 'exact', or 'substitution' without clipping);
        with clipping or 'nnls' they are the extremes over those combinations.
        Without merged channels both equal `apply`.
        """
        solver = self.resolve_solver(solver, clip)
        merged = list(self.merged_columns)
        low = high = None
        for choice in itertools.product(
            *(range(len(self.merged_columns[i])) for i in merged)
        ):
            matrix = self.matrix.copy()
            for i, a in zip(merged, choice, strict=True):
                matrix[:, i] = self.merged_columns[i][a]
            x = solve(
                matrix, values, self.order, self.nominal_shift, solver, clip=clip
            )
            low = x if low is None else np.fmin(low, x)
            high = x if high is None else np.fmax(high, x)
        return low, high


def build_model(
    isotopes: IsotopeTable,
    molecule: Molecule,
    labels: Sequence[str],
    correct_overlaps: bool = False,
    resolution: float | None = None,
    mz_calibration: float = 200,
    purity: Mapping[str, float | Mapping[str, float]] | None = None,
) -> CorrectionModel:
    """Return the correction model of a molecule and label set (cached).

    `resolution` is the resolution at `mz_calibration`. With
    `correct_overlaps` it defaults to `DEFAULT_RESOLUTION`. In plain mode it
    is only needed, and then required, when two labels share a nominal mass:
    it decides whether they are separate peaks (see the module docstring).

    `purity` maps a tracer isotope to the purity of one labelled position:
    a number (e.g. {'C13': 0.99}; the rest is the lightest isotope) or the
    full isotope vector of the certificate (e.g. {'S34': {'S34': 0.995,
    'S32': 0.004, 'S33': 0.001}}). A species then means "these positions
    come from the tracer", whatever isotope they carry. K is no longer
    triangular; see `CorrectionModel.apply` for the solvers.
    """
    return _build_model(
        isotopes,
        molecule,
        tuple(labels),
        bool(correct_overlaps),
        None if resolution is None else float(resolution),
        float(mz_calibration),
        _normalize_purity(purity, isotopes),
    )


@lru_cache(maxsize=256)
def _build_model(
    isotopes: IsotopeTable,
    molecule: Molecule,
    labels: tuple[str, ...],
    correct_overlaps: bool,
    resolution: float,
    mz_calibration: float,
    purity: tuple = (),
) -> CorrectionModel:
    duplicates = sorted({s for s in labels if labels.count(s) > 1})
    if duplicates:
        raise ValueError(f"Labels listed more than once: {duplicates}")
    # One channel per label; a channel holds one composition, or several ('A|B').
    channels = [_channel(s, molecule, isotopes) for s in labels]
    shifts = np.array(
        [_nominal_shift(ch[0], isotopes) for ch in channels], dtype=np.int64
    )
    order = tuple(sorted(range(len(labels)), key=lambda k: shifts[k]))

    if correct_overlaps and resolution is None:
        resolution = DEFAULT_RESOLUTION
    same_nominal = len(set(shifts.tolist())) < len(labels)
    window = None
    if resolution is not None and (correct_overlaps or same_nominal):
        window = min_mass_difference(
            _mass(molecule, {}, isotopes), molecule.charge, resolution, mz_calibration
        )
    _refuse_unresolved(labels, channels, shifts, window, resolution, isotopes)

    n = len(labels)
    matrix = np.zeros((n, n), dtype=np.float64)
    merged_columns = {}
    max_shift = int(shifts.max()) if n else 0
    purity_map = {tracer: dict(vector) for tracer, vector in purity}
    for i, channel in enumerate(channels):
        pure = np.array(
            [
                _species_column(
                    species, channels, shifts, max_shift, correct_overlaps,
                    window, molecule, isotopes, purity_map,
                )
                for species in channel
            ]
        )
        matrix[:, i] = pure.mean(axis=0)
        if len(channel) > 1:
            merged_columns[i] = pure

    overlaps = ()
    if correct_overlaps:
        overlaps = _direct_overlaps(labels, channels, molecule, window, isotopes)
    model = CorrectionModel(
        labels=labels,
        order=order,
        nominal_shift=shifts,
        matrix=matrix,
        correct_overlaps=correct_overlaps,
        direct_overlaps=overlaps,
        merged_columns=merged_columns,
    )
    _logger.debug("Built correction model for %s, labels %s", molecule, labels)
    return model


def _species_column(
    species, channels, shifts, max_shift, correct_overlaps, window, molecule,
    isotopes, purity,
):
    """Column of K for one species: the probability of landing in each channel.

    The species' tracer positions are taken (not free) whatever isotope they
    carry. Each realization of them (see `tracer_realizations`; without
    purity just the species itself, probability 1) is the starting
    composition; the free atoms then gain heavy isotopes (`gain_probability`).
    With impure tracer a realization is lighter than the species, so the
    species also lands in lighter channels.
    """
    free = free_atoms(molecule, species)
    column = np.zeros(len(channels), dtype=np.float64)
    realizations = tracer_realizations(species, purity, isotopes)
    if correct_overlaps:
        lowest = min(_nominal_shift(r, isotopes) for r, _ in realizations)
        gains = gain_distribution(free, isotopes, max_shift=max_shift - lowest)
    for realized, p_realized in realizations:
        base = _nominal_shift(realized, isotopes)
        for j, channel in enumerate(channels):
            d = int(shifts[j]) - base
            if d < 0:
                continue
            if correct_overlaps:
                delta = _mass_delta(realized, isotopes)
                # A gain set counts once, even when it lies within the window
                # of several compositions of a merged channel.
                targets = [_mass_delta(c, isotopes) - delta for c in channel]
                if d == 0:  # only the empty gain set has nominal shift 0
                    if any(abs(t) < window for t in targets):
                        column[j] += p_realized * gain_probability(free, {}, isotopes)
                    continue
                column[j] += p_realized * sum(
                    prob
                    for mass_delta, prob in gains.get(d, ())
                    if any(abs(mass_delta - t) < window for t in targets)
                )
            else:
                for composition in channel:
                    gained = {
                        iso: composition.get(iso, 0) - realized.get(iso, 0)
                        for iso in composition | realized
                    }
                    if any(k < 0 for k in gained.values()):
                        continue  # this composition does not contain it
                    gained = {iso: k for iso, k in gained.items() if k}
                    column[j] += p_realized * gain_probability(free, gained, isotopes)
    return column


def tracer_realizations(
    species: Composition, purity: Mapping[str, Mapping[str, float]], isotopes
) -> list[tuple[dict[str, int], float]]:
    """Heavy compositions the tracer positions of a species actually carry.

    `purity[iso]` gives, for one position labelled with tracer `iso`, the
    probability of each isotope (e.g. 13C: {'C13': 0.99, 'C12': 0.01}). n
    positions of one tracer follow the multinomial distribution of that
    vector. Returns [(composition, probability)]; a tracer without purity
    entry is pure. Without any entry: [(species, 1.0)].
    """
    if not any(iso in purity for iso in species):
        return [(species, 1.0)]
    combined: list[tuple[dict[str, int], float]] = [({}, 1.0)]
    for tracer, n in species.items():
        options = (
            _multinomial(n, purity[tracer], isotopes)
            if tracer in purity
            else [({tracer: n}, 1.0)]
        )
        merged = []
        for comp1, p1 in combined:
            for comp2, p2 in options:
                comp = dict(comp1)
                for iso, k in comp2.items():
                    comp[iso] = comp.get(iso, 0) + k
                merged.append((comp, p1 * p2))
        combined = merged
    return [(c, p) for c, p in combined if p > 0]


def _multinomial(n, vector, isotopes):
    """Outcomes of n positions with isotope probabilities `vector` (heavy only)."""
    items = list(vector.items())
    outcomes = []

    def walk(index, remaining, counts, prob):
        if index == len(items) - 1:
            iso, f = items[index]
            counts = {**counts, iso: remaining}
            prob *= f**remaining
            if prob > 0:
                heavy = {
                    i: k
                    for i, k in counts.items()
                    if k and i != isotopes.lightest[element_of(i)]
                }
                outcomes.append((heavy, prob))
            return
        iso, f = items[index]
        for k in range(remaining + 1):
            walk(
                index + 1,
                remaining - k,
                {**counts, iso: k},
                prob * comb(remaining, k) * f**k,
            )

    walk(0, n, {}, 1.0)
    return outcomes


def _normalize_purity(purity, isotopes) -> tuple:
    """Hashable, checked form of `purity`: ((tracer, ((isotope, p), ...)), ...)."""
    if not purity:
        return ()
    normalized = []
    for tracer, value in sorted(purity.items()):
        if tracer not in isotopes.mass:
            raise ValueError(f"Purity: isotope {tracer} not in isotopes file")
        element = element_of(tracer)
        light = isotopes.lightest[element]
        if tracer == light:
            raise ValueError(f"Purity: {tracer} is the lightest isotope of {element}")
        if isinstance(value, Mapping):
            vector = {iso: float(p) for iso, p in value.items()}
        else:
            p = float(value)
            vector = {tracer: p, light: 1.0 - p}
        for iso, p in vector.items():
            if iso not in isotopes.mass or element_of(iso) != element:
                raise ValueError(f"Purity of {tracer}: {iso} is not an isotope of {element}")
            if not 0.0 <= p <= 1.0:
                raise ValueError(f"Purity of {tracer}: {iso} = {p} not in [0, 1]")
        if tracer not in vector or vector[tracer] <= 0:
            raise ValueError(f"Purity of {tracer} must give {tracer} a probability > 0")
        if abs(sum(vector.values()) - 1.0) > 1e-6:
            raise ValueError(
                f"Purity of {tracer}: probabilities sum to {sum(vector.values())}, not 1"
            )
        normalized.append((tracer, tuple(sorted(vector.items()))))
    return tuple(normalized)


def _refuse_unresolved(labels, channels, shifts, window, resolution, isotopes):
    """Raise ValueError for two channels of one nominal mass that are one peak."""
    for a, b in itertools.combinations(range(len(labels)), 2):
        if shifts[a] != shifts[b]:
            continue
        dm = min(
            abs(_mass_delta(x, isotopes) - _mass_delta(y, isotopes))
            for x in channels[a]
            for y in channels[b]
        )
        if any(x == y for x in channels[a] for y in channels[b]):
            raise ValueError(
                f"Labels {labels[a]!r} and {labels[b]!r} have the same composition"
            )
        merge = f"'{labels[a]}|{labels[b]}'"
        if window is None:
            raise ValueError(
                f"Labels {labels[a]!r} and {labels[b]!r} have the same nominal mass "
                f"and differ by {dm * 1000:.1f} mDa. Give the resolution of the "
                "measurement (resolution and mz_calibration; on the command line "
                "--resolution and --mz-calibration) so PICor can check that they "
                f"are separate peaks, or measure them as one column {merge}."
            )
        if dm < window:
            needed = resolution * window / dm if dm > 0 else float("inf")
            raise ValueError(
                f"Labels {labels[a]!r} and {labels[b]!r} have the same nominal mass "
                f"and differ by {dm * 1000:.1f} mDa, but at resolution "
                f"{resolution:,.0f} peaks of this molecule need "
                f"{window * 1000:.1f} mDa to be resolved: they are one peak and "
                "cannot be corrected as two species. Resolving them needs a "
                f"resolution above {needed:,.0f} (or a higher charge state). "
                "Otherwise drop a label that cannot occur, or give the peak as "
                f"one column {merge} to correct the sum."
            )


def _direct_overlaps(labels, channels, molecule, window, isotopes):
    masses = [[_mass(molecule, c, isotopes) for c in ch] for ch in channels]
    return tuple(
        (labels[a], labels[b])
        for a in range(len(labels))
        for b in range(a + 1, len(labels))
        if min(abs(x - y) for x in masses[a] for y in masses[b]) < window
    )


def _channel(
    label: str, molecule: Molecule, isotopes: IsotopeTable
) -> tuple[dict[str, int], ...]:
    """Compositions measured in one column: one, or several for 'A|B|...'."""
    channel = tuple(_species(part, molecule, isotopes) for part in label.split("|"))
    if len(channel) > 1:
        if len({_nominal_shift(c, isotopes) for c in channel}) > 1:
            raise ValueError(
                f"Merged label {label!r}: all parts must have the same nominal mass"
            )
        if len({tuple(sorted(c.items())) for c in channel}) < len(channel):
            raise ValueError(f"Merged label {label!r}: a composition is listed twice")
    return channel


def _nominal_shift(species: Composition, isotopes: IsotopeTable) -> int:
    return sum(n * isotopes.shift[iso] for iso, n in species.items())


def _species(label: str, molecule: Molecule, isotopes: IsotopeTable) -> dict[str, int]:
    """Heavy isotope -> count of a label string, checked against the molecule."""
    items: LabelItems = parse_label(label)
    counts = molecule.counts
    per_element: dict[str, int] = {}
    for isotope, n in items:
        if isotope not in isotopes.mass:
            raise ValueError(f"Label {label!r}: isotope {isotope} not in isotopes file")
        element = element_of(isotope)
        if element not in counts:
            raise ValueError(f"Label {label!r}: molecule has no {element}")
        if isotope == isotopes.lightest[element]:
            raise ValueError(
                f"Label {label!r}: {isotope} is the lightest isotope of {element}; "
                "labels name heavy isotopes only"
            )
        per_element[element] = per_element.get(element, 0) + n
        if per_element[element] > counts[element]:
            raise ValueError(
                f"Label {label!r}: more {element} isotopes than {element} atoms "
                f"({counts[element]})"
            )
    return dict(items)


def _mass_delta(species: Composition, isotopes: IsotopeTable) -> float:
    """Exact mass gained by the heavy isotopes of a composition."""
    mass, lightest = isotopes.mass, isotopes.lightest
    return sum(
        n * float(mass[iso] - mass[lightest[element_of(iso)]])
        for iso, n in species.items()
    )


def _mass(molecule: Molecule, species: Composition, isotopes: IsotopeTable) -> float:
    """Exact mass of a composition, counting every element of the formula."""
    light = sum(
        n * float(isotopes.mass[isotopes.lightest[element]])
        for element, n in molecule.formula
    )
    return light + _mass_delta(species, isotopes)
