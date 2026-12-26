"""statevectorplot.py

Complex-amplitude visualization and analysis for QuantumSim.

Purpose
-------
Where :mod:`simulator.histogram` turns a *probability* distribution
into display-ready data, this module turns the full complex quantum
state -- every amplitude's real part, imaginary part, magnitude,
probability, and phase -- into the same kind of display-ready data.
It is the natural source for amplitude bar charts, phase-color wheels,
complex-plane scatter plots, or a 3D Bloch/Q-sphere-style view.

Like ``histogram.py``, this module contains no quantum mechanics of
its own: it never applies a gate or evolves a state. It only ever
sees a finished, normalized state vector (produced elsewhere, by the
Born-rule machinery in ``statevector.py``) and turns it into plain
numbers a UI can render.

Features
--------
* Build a plot dataset from a :class:`~simulator.statevector.StateVector`
  or a raw complex amplitude sequence.
* Automatic computational-basis labels (``"|01>"`` style, matching
  :mod:`simulator.histogram` and :func:`simulator.utils.basis_label`),
  or custom labels with strict length/type validation.
* Per-state real part, imaginary part, magnitude, Born-rule probability,
  and phase (radians and degrees).
* Sorting (by probability), Top-N truncation, and near-zero-amplitude
  filtering -- composable, read-only views, matching the interface
  shape of :class:`simulator.histogram.Histogram` so the two modules
  feel like siblings.
* Descriptive statistics: strongest/weakest amplitude, most probable
  state, total probability, non-zero amplitude count, average
  probability, and a reference ("global") phase.
* Configurable decimal precision for display, independent of the
  full-precision values used internally.
* ``to_dict()`` / ``to_json()`` / ``from_dict()`` for frontend-friendly
  export -- plain lists/floats, no backend-specific plotting objects --
  suitable for Plotly, Chart.js, Three.js, or a React component.

Dependencies
------------
* ``numpy`` -- vectorized complex-amplitude arithmetic.
* :mod:`simulator.utils` -- reuses ``basis_label``, ``is_power_of_two``,
  and ``is_normalized`` rather than re-implementing them, so the
  quantum-state math lives in exactly one place.
* :mod:`simulator.statevector` -- ``StateVector.amplitudes`` /
  ``StateVector.num_qubits`` are the typical source of the raw data.

Integration with ``simulator.py``, ``statevector.py``, and ``histogram.py``
-----------------------------------------------------------------------------
* :meth:`StateVectorPlot.from_statevector` consumes a
  :class:`~simulator.statevector.StateVector` directly (e.g. from
  ``QuantumSimulator.statevector()``), reusing its ``amplitudes`` and
  ``num_qubits`` for labels.
* Default labels use the exact same ``"|01>"`` ket notation as
  :mod:`simulator.histogram`, so an amplitude plot and a probability
  histogram built from the same state line up state-for-state.
* :meth:`StateVectorPlot.probabilities` matches
  ``StateVector.probabilities()`` exactly (Born rule, ``|amplitude|^2``)
  and can be fed straight into
  :meth:`simulator.histogram.Histogram.from_probability_dict` if a
  caller wants both an amplitude plot and a probability histogram from
  one already-validated state.
* This module intentionally does **not** import ``simulator.py``, to
  avoid a circular dependency (mirroring ``histogram.py``);
  ``QuantumSimulator`` may import ``StateVectorPlot`` in the future
  without issue. It also does not depend on the single-qubit Bloch
  coordinates returned by ``QuantumSimulator.bloch_data()`` -- that
  stays a separate, per-qubit reduced-state view, distinct from the
  full-register amplitude view here.

Extension points (not implemented here, but designed for)
-----------------------------------------------------------
The read-only, immutable design keeps the door open for, without
requiring changes to this module:

* Animated state evolution / step-by-step visualization -- a caller
  can build one :class:`StateVectorPlot` per circuit step and diff
  their ``to_dict()`` outputs.
* Probability/state comparison across two or more
  :class:`StateVectorPlot` instances (e.g. via :meth:`fidelity_with`
  or a future ``compare()`` helper).
* Density-matrix visualization -- :class:`StateVectorStatistics`
  deliberately stays vector-only; a sibling class can consume
  ``StateVector.density_matrix()`` the same way this one consumes
  ``StateVector.amplitudes``.
* Interactive exploration (e.g. a slider over ``top_n``) -- already
  supported today via :meth:`StateVectorPlot.entries`'s parameters.

Typical usage example::

    from simulator.statevector import StateVector
    from simulator.statevectorplot import StateVectorPlot

    state = StateVector.from_amplitudes([1, 0, 0, 1])  # Bell-like state
    plot = StateVectorPlot.from_statevector(state)

    for entry in plot.entries(sort=True, filter_zero=True):
        print(entry.label, entry.magnitude, entry.phase_radians)

    print(plot.statistics().global_phase_radians)
    payload = plot.to_json(sort=True, top_n=2)
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from functools import cached_property
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from simulator.statevector import StateVector
from simulator.utils import basis_label, is_normalized, is_power_of_two

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


__all__ = [
    "StateVectorPlot",
    "AmplitudeEntry",
    "StateVectorStatistics",
    "StateVectorPlotError",
    "EmptyStateVectorError",
    "InvalidDimensionError",
    "InvalidAmplitudeError",
    "NonNormalizedStateError",
    "LabelMismatchError",
    "InvalidSelectionError",
]


# ==========================================================================
# Custom exceptions
# ==========================================================================
class StateVectorPlotError(Exception):
    """Base class for every exception raised by :mod:`statevectorplot`.

    Catching just this one type is sufficient to cover every failure
    mode of :class:`StateVectorPlot` construction, validation, or
    export.
    """


class EmptyStateVectorError(StateVectorPlotError):
    """Raised when a plot is built from an empty amplitude vector."""


class InvalidDimensionError(StateVectorPlotError):
    """Raised when the amplitude vector's length is not a power of two.

    A valid n-qubit state vector always has exactly ``2 ** n``
    amplitudes.
    """


class InvalidAmplitudeError(StateVectorPlotError):
    """Raised when amplitude values are missing, malformed, or invalid.

    Covers ``None`` input, unsupported input types, non-numeric
    values, and NaN/Infinity amplitudes.
    """


class NonNormalizedStateError(StateVectorPlotError):
    """Raised when the amplitude vector does not satisfy the Born rule.

    That is, when ``sum(|amplitude|^2)`` is not ``1`` within tolerance.
    """


class LabelMismatchError(StateVectorPlotError):
    """Raised when supplied labels are invalid or do not match the data.

    Covers ``None``/empty/non-string labels and a label count that does
    not match the number of amplitudes.
    """


class InvalidSelectionError(StateVectorPlotError):
    """Raised when a requested view or index cannot be satisfied.

    Covers out-of-range basis indices and an invalid ``top_n`` (e.g.
    zero, negative, or larger than the number of states).
    """


# ==========================================================================
# Data structures
# ==========================================================================
@dataclass(frozen=True)
class AmplitudeEntry:
    """A single basis state's complex amplitude, decomposed for display.

    Attributes:
        index: Position of this state in the original, unsorted
            amplitude vector (stable regardless of any sorting/
            filtering applied when the entry was produced).
        label: Display label for this state (e.g. ``"|01>"`` or a
            user-supplied custom label).
        real: Real part of the amplitude, rounded to the requesting
            call's precision.
        imaginary: Imaginary part of the amplitude, rounded to the
            requesting call's precision.
        magnitude: ``|amplitude|``, rounded to the requesting call's
            precision.
        probability: Born-rule measurement probability
            (``|amplitude|^2``), rounded to the requesting call's
            precision.
        phase_radians: ``arg(amplitude)`` in radians, rounded to the
            requesting call's precision. ``0.0`` for a
            (near-)zero-magnitude amplitude, whose phase is undefined.
        phase_degrees: The same phase in degrees, rounded independently
            (not derived from the already-rounded radian value, to
            avoid compounding rounding error).
    """

    index: int
    label: str
    real: float
    imaginary: float
    magnitude: float
    probability: float
    phase_radians: float
    phase_degrees: float

    def to_dict(self) -> Dict[str, object]:
        """Serialize this entry into a JSON-safe dictionary.

        Returns:
            A dictionary with every field of this entry.
        """
        return {
            "index": self.index,
            "label": self.label,
            "real": self.real,
            "imaginary": self.imaginary,
            "magnitude": self.magnitude,
            "probability": self.probability,
            "phase_radians": self.phase_radians,
            "phase_degrees": self.phase_degrees,
        }


@dataclass(frozen=True)
class StateVectorStatistics:
    """Descriptive statistics for a complex quantum state vector.

    All values are computed from the full, unfiltered amplitude vector
    stored on the owning :class:`StateVectorPlot` -- they are
    unaffected by any ``sort`` / ``top_n`` / ``filter_zero`` view
    applied elsewhere.

    Attributes:
        num_qubits: Number of qubits represented by the state.
        dimension: Hilbert space dimension (``2 ** num_qubits``).
        max_amplitude_label: Label of the largest-magnitude amplitude.
        max_amplitude_magnitude: That amplitude's magnitude.
        min_amplitude_label: Label of the smallest-magnitude amplitude.
        min_amplitude_magnitude: That amplitude's magnitude.
        most_probable_label: Label of the single most probable state
            (identical to ``max_amplitude_label`` -- probability is a
            monotonic function of magnitude -- kept as a separate,
            explicitly-named field for readability at call sites).
        most_probable_probability: Probability of that state.
        probability_sum: Sum of all probabilities. ``1.0`` within
            tolerance for any validly constructed state; reported
            explicitly as a sanity-check value for consumers.
        nonzero_count: Number of amplitudes with magnitude above the
            zero-tolerance threshold used when the plot was built.
        average_probability: Arithmetic mean probability
            (``1 / dimension`` for a uniform-magnitude state).
        global_phase_radians: The phase of the largest-magnitude
            amplitude, in radians. Global phase is only physically
            meaningful up to an arbitrary reference; the
            largest-magnitude amplitude is used as that reference
            since it is the most numerically stable choice.
        global_phase_degrees: The same reference phase, in degrees.
    """

    num_qubits: int
    dimension: int
    max_amplitude_label: str
    max_amplitude_magnitude: float
    min_amplitude_label: str
    min_amplitude_magnitude: float
    most_probable_label: str
    most_probable_probability: float
    probability_sum: float
    nonzero_count: int
    average_probability: float
    global_phase_radians: float
    global_phase_degrees: float

    def to_dict(self) -> Dict[str, object]:
        """Serialize these statistics into a JSON-safe dictionary.

        Returns:
            A flat dictionary of all statistic fields.
        """
        return {
            "num_qubits": self.num_qubits,
            "dimension": self.dimension,
            "max_amplitude_label": self.max_amplitude_label,
            "max_amplitude_magnitude": self.max_amplitude_magnitude,
            "min_amplitude_label": self.min_amplitude_label,
            "min_amplitude_magnitude": self.min_amplitude_magnitude,
            "most_probable_label": self.most_probable_label,
            "most_probable_probability": self.most_probable_probability,
            "probability_sum": self.probability_sum,
            "nonzero_count": self.nonzero_count,
            "average_probability": self.average_probability,
            "global_phase_radians": self.global_phase_radians,
            "global_phase_degrees": self.global_phase_degrees,
        }


# ==========================================================================
# StateVectorPlot
# ==========================================================================
class StateVectorPlot:
    """An immutable, display-ready view of a complex quantum state vector.

    A :class:`StateVectorPlot` wraps a validated, normalized amplitude
    vector together with a matching set of labels. Once constructed, it
    never mutates its underlying data -- sorting, Top-N truncation, and
    near-zero filtering are all read-only *views* produced by
    :meth:`entries` / :meth:`to_dict`, so the same plot can be rendered
    multiple ways without rebuilding or re-validating it.

    Attributes:
        precision: Default number of decimal places used when rounding
            values for display (does not affect the internal,
            full-precision values used for :meth:`statistics`).
    """

    #: Amplitudes with magnitude at or below this value are treated as
    #: exactly zero for the purposes of :meth:`entries`'s
    #: ``filter_zero`` option and :class:`StateVectorStatistics`'s
    #: ``nonzero_count``.
    ZERO_TOLERANCE: float = 1e-12

    #: Default tolerance used by :meth:`__init__` when checking that
    #: ``sum(|amplitude|^2) == 1``.
    NORMALIZATION_TOLERANCE: float = 1e-6

    def __init__(
        self,
        amplitudes: Sequence[complex],
        labels: Optional[Sequence[str]] = None,
        *,
        precision: int = 6,
        normalization_tolerance: float = NORMALIZATION_TOLERANCE,
    ) -> None:
        """Build and validate a plot dataset from raw complex amplitudes.

        Args:
            amplitudes: A non-empty sequence of finite complex numbers
                whose length is a power of two and which satisfies the
                Born-rule normalization condition
                (``sum(|amplitude|^2) == 1``, within tolerance).
            labels: Optional display labels, one per amplitude, in the
                same order. If omitted, computational-basis ket
                notation is generated automatically (e.g. ``"|01>"``).
            precision: Default number of decimal places used when
                rounding values for display. Must be a non-negative
                integer.
            normalization_tolerance: Absolute tolerance used when
                checking ``sum(|amplitude|^2) == 1``.

        Raises:
            EmptyStateVectorError: If ``amplitudes`` is empty.
            InvalidAmplitudeError: If ``amplitudes`` is ``None``, of an
                unsupported type, or contains non-numeric/NaN/infinite
                values.
            InvalidDimensionError: If ``len(amplitudes)`` is not a
                power of two.
            NonNormalizedStateError: If ``amplitudes`` does not satisfy
                the Born-rule normalization condition.
            LabelMismatchError: If ``labels`` is supplied but contains
                non-string/empty entries or does not match
                ``len(amplitudes)``.
            ValueError: If ``precision`` is negative.
        """
        if precision < 0:
            raise ValueError(f"precision must be >= 0, got {precision}.")

        self._amplitudes: np.ndarray = self._validate_amplitudes(
            amplitudes, tol=normalization_tolerance
        )
        self._num_qubits: int = int(np.log2(self._amplitudes.size))
        self._labels: Tuple[str, ...] = self._validate_labels(
            labels, self._amplitudes.size, self._num_qubits
        )
        self.precision: int = precision

        logger.debug(
            "StateVectorPlot built with %d qubit(s), %d amplitude(s), precision=%d.",
            self._num_qubits,
            self._amplitudes.size,
            precision,
        )

    # ---------------------------------------------------------------- #
    # Alternative constructors
    # ---------------------------------------------------------------- #
    @classmethod
    def from_statevector(
        cls,
        state: StateVector,
        *,
        labels: Optional[Sequence[str]] = None,
        precision: int = 6,
    ) -> "StateVectorPlot":
        """Build a plot directly from a :class:`StateVector`.

        Args:
            state: The quantum state to visualize, via
                :attr:`StateVector.amplitudes`.
            labels: Optional custom labels; defaults to computational
                basis ket notation (e.g. ``"|01>"``) derived from
                ``state.num_qubits``.
            precision: Default display precision (see :meth:`__init__`).

        Returns:
            A new :class:`StateVectorPlot`.

        Raises:
            TypeError: If ``state`` is not a :class:`StateVector`.
            LabelMismatchError: If custom ``labels`` don't match the
                state's dimension.
        """
        if not isinstance(state, StateVector):
            raise TypeError(f"Expected a StateVector, got {type(state).__name__}.")
        return cls(state.amplitudes, labels, precision=precision)

    @classmethod
    def from_amplitudes(
        cls,
        amplitudes: Sequence[complex],
        *,
        labels: Optional[Sequence[str]] = None,
        precision: int = 6,
    ) -> "StateVectorPlot":
        """Build a plot from a raw complex amplitude sequence.

        Equivalent to calling :meth:`__init__` directly; provided so
        every constructor in this module reads the same way as its
        :mod:`simulator.histogram` counterpart.

        Args:
            amplitudes: See :meth:`__init__`.
            labels: See :meth:`__init__`.
            precision: See :meth:`__init__`.

        Returns:
            A new :class:`StateVectorPlot`.
        """
        return cls(amplitudes, labels, precision=precision)

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "StateVectorPlot":
        """Reconstruct a plot previously serialized with :meth:`to_dict`.

        Args:
            data: A mapping in one of three shapes:

                * ``{"real": [...], "imaginary": [...]}`` (with an
                  optional ``"labels"`` key) -- the exact amplitude is
                  recovered.
                * ``{"magnitude": [...], "phase_radians": [...]}``
                  (with an optional ``"labels"`` key) -- the amplitude
                  is reconstructed as ``magnitude * exp(1j * phase)``.
                * ``{"entries": [...]}`` -- a list of
                  ``AmplitudeEntry.to_dict()``-shaped mappings, as
                  produced by
                  ``[e.to_dict() for e in plot.entries()]``.

        Returns:
            A new :class:`StateVectorPlot` reconstructed from ``data``.

        Raises:
            StateVectorPlotError: If ``data`` does not contain a
                recognizable amplitude payload.
            InvalidAmplitudeError: If the recovered amplitudes are
                invalid.
            InvalidDimensionError: If the recovered amplitudes' length
                is not a power of two.
            NonNormalizedStateError: If the recovered amplitudes are
                not normalized.
            LabelMismatchError: If the recovered labels are invalid.
        """
        if data is None:
            raise StateVectorPlotError("data must not be None.")

        labels = data.get("labels")
        precision = int(data.get("precision", 6)) if hasattr(data, "get") else 6

        if "real" in data and "imaginary" in data:
            real = np.asarray(data["real"], dtype=float)
            imaginary = np.asarray(data["imaginary"], dtype=float)
            amplitudes = real + 1j * imaginary
        elif "magnitude" in data and "phase_radians" in data:
            magnitude = np.asarray(data["magnitude"], dtype=float)
            phase = np.asarray(data["phase_radians"], dtype=float)
            amplitudes = magnitude * np.exp(1j * phase)
        elif "entries" in data:
            entries = list(data["entries"])
            amplitudes = [
                complex(entry["real"], entry["imaginary"]) for entry in entries
            ]
            labels = [entry["label"] for entry in entries]
        else:
            raise StateVectorPlotError(
                "data must contain either a 'real'+'imaginary' pair, a "
                "'magnitude'+'phase_radians' pair, or an 'entries' key; "
                f"got keys {sorted(data.keys())!r}."
            )

        return cls(amplitudes, labels, precision=precision)

    # ---------------------------------------------------------------- #
    # Properties
    # ---------------------------------------------------------------- #
    @property
    def amplitudes(self) -> np.ndarray:
        """Return a copy of the full-precision complex amplitude array.

        Returns:
            A NumPy array of shape ``(dimension,)`` and dtype
            ``complex``. A copy is returned so callers cannot mutate
            the plot's internal state.
        """
        return self._amplitudes.copy()

    @property
    def labels(self) -> Tuple[str, ...]:
        """Return the display labels, in the original (unsorted) order."""
        return self._labels

    @property
    def num_qubits(self) -> int:
        """Return the number of qubits represented by this state."""
        return self._num_qubits

    @property
    def dimension(self) -> int:
        """Return the Hilbert space dimension (``2 ** num_qubits``)."""
        return self._amplitudes.size

    def probabilities(self) -> np.ndarray:
        """Return the Born-rule measurement probabilities.

        Matches :meth:`StateVector.probabilities` exactly, so a
        :class:`StateVectorPlot` built from the same state as a
        :class:`simulator.histogram.Histogram` will agree on every
        value.

        Returns:
            A NumPy array of shape ``(dimension,)``.
        """
        return np.abs(self._amplitudes) ** 2

    @cached_property
    def _magnitudes(self) -> np.ndarray:
        """Cached ``|amplitude|`` for every basis state."""
        return np.abs(self._amplitudes)

    @cached_property
    def _descending_probability_order(self) -> np.ndarray:
        """Return indices that sort amplitudes by descending probability.

        Cached because sorting is the common case for both
        :meth:`entries` and :meth:`to_dict`, and the underlying data
        never changes after construction. Sorting by probability is
        equivalent to sorting by magnitude (probability is a monotonic
        function of magnitude) but matches
        :class:`simulator.histogram.Histogram`'s sort key for
        consistency between the two modules.
        """
        return np.argsort(self._magnitudes, kind="stable")[::-1]

    # ---------------------------------------------------------------- #
    # Views: entries()
    # ---------------------------------------------------------------- #
    def entries(
        self,
        *,
        sort: bool = False,
        top_n: Optional[int] = None,
        filter_zero: bool = False,
        precision: Optional[int] = None,
    ) -> List[AmplitudeEntry]:
        """Return the state as a list of display-ready amplitude entries.

        Sorting, truncation, and filtering are independent, composable
        options applied to a read-only view -- the plot's own stored
        data is never modified.

        Args:
            sort: If ``True``, entries are returned in descending
                probability order (ties broken by original index).
                Implied automatically when ``top_n`` is given.
            top_n: If given, return at most this many entries (the
                highest-probability ones). Must be a positive integer.
            filter_zero: If ``True``, omit states whose magnitude is at
                or below :attr:`ZERO_TOLERANCE`.
            precision: Decimal places to round displayed values to.
                Defaults to :attr:`precision`.

        Returns:
            A list of :class:`AmplitudeEntry` in the requested order.

        Raises:
            InvalidSelectionError: If ``top_n`` is not a positive
                integer, or exceeds :attr:`dimension`.
        """
        effective_precision = self.precision if precision is None else precision
        if effective_precision < 0:
            raise ValueError(f"precision must be >= 0, got {effective_precision}.")

        if top_n is not None:
            self._validate_top_n(top_n)
            sort = True

        indices = self._descending_probability_order if sort else np.arange(self.dimension)

        entries = [
            self._build_entry(int(index), effective_precision)
            for index in indices
            if not filter_zero or self._magnitudes[index] > self.ZERO_TOLERANCE
        ]

        if top_n is not None:
            entries = entries[:top_n]

        logger.debug(
            "entries(sort=%s, top_n=%s, filter_zero=%s) -> %d entries.",
            sort, top_n, filter_zero, len(entries),
        )
        return entries

    def entry_at(self, index: int) -> AmplitudeEntry:
        """Return the entry for a single basis state, by original index.

        Args:
            index: Position in the original (unsorted) amplitude
                vector.

        Returns:
            The :class:`AmplitudeEntry` for ``index``.

        Raises:
            InvalidSelectionError: If ``index`` is out of range.
        """
        if not isinstance(index, (int, np.integer)) or not (0 <= index < self.dimension):
            raise InvalidSelectionError(
                f"index must be an int in [0, {self.dimension}), got {index!r}."
            )
        return self._build_entry(int(index), self.precision)

    def _build_entry(self, index: int, precision: int) -> AmplitudeEntry:
        """Construct a single, precision-rounded :class:`AmplitudeEntry`.

        Args:
            index: Position in the original (unsorted) amplitude
                vector.
            precision: Decimal places to round every field to.

        Returns:
            A new :class:`AmplitudeEntry`.
        """
        amplitude = self._amplitudes[index]
        magnitude = float(self._magnitudes[index])
        raw_phase = float(np.angle(amplitude)) if magnitude > self.ZERO_TOLERANCE else 0.0

        return AmplitudeEntry(
            index=index,
            label=self._labels[index],
            real=round(float(amplitude.real), precision),
            imaginary=round(float(amplitude.imag), precision),
            magnitude=round(magnitude, precision),
            probability=round(magnitude ** 2, precision),
            phase_radians=round(raw_phase, precision),
            phase_degrees=round(float(np.degrees(raw_phase)), precision),
        )

    # ---------------------------------------------------------------- #
    # Statistics
    # ---------------------------------------------------------------- #
    @cached_property
    def _statistics(self) -> StateVectorStatistics:
        """Compute (and cache) descriptive statistics for this state."""
        magnitudes = self._magnitudes
        probabilities = magnitudes ** 2

        max_idx = int(np.argmax(magnitudes))
        min_idx = int(np.argmin(magnitudes))
        nonzero = int(np.count_nonzero(magnitudes > self.ZERO_TOLERANCE))

        reference_phase = float(np.angle(self._amplitudes[max_idx]))

        return StateVectorStatistics(
            num_qubits=self._num_qubits,
            dimension=self.dimension,
            max_amplitude_label=self._labels[max_idx],
            max_amplitude_magnitude=float(magnitudes[max_idx]),
            min_amplitude_label=self._labels[min_idx],
            min_amplitude_magnitude=float(magnitudes[min_idx]),
            most_probable_label=self._labels[max_idx],
            most_probable_probability=float(probabilities[max_idx]),
            probability_sum=float(np.sum(probabilities)),
            nonzero_count=nonzero,
            average_probability=float(np.mean(probabilities)),
            global_phase_radians=reference_phase,
            global_phase_degrees=float(np.degrees(reference_phase)),
        )

    def statistics(self) -> StateVectorStatistics:
        """Return descriptive statistics for the full state.

        Computed once and cached; always reflects the complete,
        unfiltered amplitude vector regardless of any view previously
        requested from :meth:`entries`.

        Returns:
            A :class:`StateVectorStatistics` instance.
        """
        return self._statistics

    # Convenience scalar accessors (thin wrappers over `statistics()`,
    # provided so callers who only need one number don't have to build
    # the full StateVectorStatistics dataclass themselves).
    def max_amplitude(self) -> Tuple[str, float]:
        """Return the ``(label, magnitude)`` of the strongest amplitude."""
        stats = self._statistics
        return stats.max_amplitude_label, stats.max_amplitude_magnitude

    def min_amplitude(self) -> Tuple[str, float]:
        """Return the ``(label, magnitude)`` of the weakest amplitude."""
        stats = self._statistics
        return stats.min_amplitude_label, stats.min_amplitude_magnitude

    def most_probable_state(self) -> Tuple[str, float]:
        """Return the ``(label, probability)`` of the most probable state."""
        stats = self._statistics
        return stats.most_probable_label, stats.most_probable_probability

    def probability_sum(self) -> float:
        """Return the sum of all measurement probabilities (``~1.0``)."""
        return self._statistics.probability_sum

    def nonzero_count(self) -> int:
        """Return the number of states with non-negligible amplitude."""
        return self._statistics.nonzero_count

    def average_probability(self) -> float:
        """Return the arithmetic mean probability across all states."""
        return self._statistics.average_probability

    def global_phase(self, *, degrees: bool = False) -> float:
        """Return the reference ("global") phase of this state.

        See :attr:`StateVectorStatistics.global_phase_radians` for the
        convention used.

        Args:
            degrees: If ``True``, return degrees instead of radians.

        Returns:
            The reference phase, in the requested unit.
        """
        stats = self._statistics
        return stats.global_phase_degrees if degrees else stats.global_phase_radians

    def fidelity_with(self, other: "StateVectorPlot") -> float:
        """Compute ``|<self|other>|^2`` with another :class:`StateVectorPlot`.

        A thin, read-only convenience for state-comparison use cases
        (see the module docstring's extension-points section) -- it
        does not require constructing a :class:`StateVector` first.

        Args:
            other: The plot to compare against.

        Returns:
            The fidelity, in ``[0, 1]``.

        Raises:
            TypeError: If ``other`` is not a :class:`StateVectorPlot`.
            ValueError: If the two states have different dimensions.
        """
        if not isinstance(other, StateVectorPlot):
            raise TypeError(f"Expected a StateVectorPlot, got {type(other).__name__}.")
        if other.dimension != self.dimension:
            raise ValueError(
                f"Dimension mismatch: {self.dimension} vs {other.dimension}. "
                "Fidelity requires both states to live in the same Hilbert space."
            )
        overlap = np.vdot(self._amplitudes, other._amplitudes)
        return float(np.abs(overlap) ** 2)

    # ---------------------------------------------------------------- #
    # Export
    # ---------------------------------------------------------------- #
    def to_dict(
        self,
        *,
        sort: bool = False,
        top_n: Optional[int] = None,
        filter_zero: bool = False,
        precision: Optional[int] = None,
    ) -> Dict[str, object]:
        """Export this plot as a JSON-safe, frontend-friendly dictionary.

        The output uses only plain lists/floats/ints/strings (no
        backend-specific plotting objects), so it can be handed
        directly to Plotly, Chart.js, Three.js, or a React component.
        Parallel ``labels``/``real``/``imaginary``/``magnitude``/
        ``probability``/``phase_radians``/``phase_degrees`` arrays are
        included at the top level (matching the shape requested by
        typical frontend consumers), alongside the fuller ``entries``
        list and ``statistics``.

        Args:
            sort: See :meth:`entries`.
            top_n: See :meth:`entries`. Note this truncates the
                array/``entries`` fields, but ``statistics`` always
                reflects the full state.
            filter_zero: See :meth:`entries`.
            precision: See :meth:`entries`.

        Returns:
            A dictionary with ``labels``, ``real``, ``imaginary``,
            ``magnitude``, ``probability``, ``phase_radians``,
            ``phase_degrees``, ``entries``, ``statistics``, and
            ``metadata`` keys.

        Raises:
            InvalidSelectionError: If ``top_n`` is invalid (see
                :meth:`entries`).
        """
        view = self.entries(sort=sort, top_n=top_n, filter_zero=filter_zero, precision=precision)
        return {
            "labels": [entry.label for entry in view],
            "real": [entry.real for entry in view],
            "imaginary": [entry.imaginary for entry in view],
            "magnitude": [entry.magnitude for entry in view],
            "probability": [entry.probability for entry in view],
            "phase_radians": [entry.phase_radians for entry in view],
            "phase_degrees": [entry.phase_degrees for entry in view],
            "entries": [entry.to_dict() for entry in view],
            "statistics": self.statistics().to_dict(),
            "metadata": {
                "num_qubits": self.num_qubits,
                "dimension": self.dimension,
                "displayed_states": len(view),
                "precision": self.precision if precision is None else precision,
                "sorted": sort or top_n is not None,
                "filtered_zero": filter_zero,
            },
        }

    def to_json(
        self,
        *,
        sort: bool = False,
        top_n: Optional[int] = None,
        filter_zero: bool = False,
        precision: Optional[int] = None,
        indent: Optional[int] = None,
    ) -> str:
        """Export this plot as a JSON string.

        Args:
            sort: See :meth:`entries`.
            top_n: See :meth:`entries`.
            filter_zero: See :meth:`entries`.
            precision: See :meth:`entries`.
            indent: Optional indentation passed through to
                ``json.dumps`` for pretty-printing.

        Returns:
            A JSON-encoded string equivalent to
            ``json.dumps(self.to_dict(...))``.
        """
        payload = self.to_dict(sort=sort, top_n=top_n, filter_zero=filter_zero, precision=precision)
        return json.dumps(payload, indent=indent)

    # ---------------------------------------------------------------- #
    # Validation helpers
    # ---------------------------------------------------------------- #
    @staticmethod
    def _validate_amplitudes(
        amplitudes: Optional[Sequence[complex]], *, tol: float
    ) -> np.ndarray:
        """Validate and normalize raw amplitude input into a complex array.

        Args:
            amplitudes: The raw sequence supplied by the caller.
            tol: Absolute tolerance for the normalization check.

        Returns:
            A 1-D ``complex128`` NumPy array.

        Raises:
            InvalidAmplitudeError: If ``amplitudes`` is ``None``, of an
                unsupported type, or contains non-numeric/NaN/infinite
                values.
            EmptyStateVectorError: If ``amplitudes`` is empty.
            InvalidDimensionError: If the length is not a power of two.
            NonNormalizedStateError: If the vector is not normalized.
        """
        if amplitudes is None:
            raise InvalidAmplitudeError("amplitudes must not be None.")
        if isinstance(amplitudes, (str, bytes, Mapping)):
            raise InvalidAmplitudeError(
                f"amplitudes must be a sequence of numbers, got "
                f"{type(amplitudes).__name__}."
            )

        try:
            array = np.asarray(amplitudes, dtype=complex)
        except (TypeError, ValueError) as exc:
            raise InvalidAmplitudeError(
                f"amplitudes must contain only numeric (real or complex) "
                f"values: {exc}"
            ) from exc

        if array.ndim != 1:
            raise InvalidAmplitudeError(
                f"amplitudes must be one-dimensional, got shape {array.shape}."
            )
        if array.size == 0:
            raise EmptyStateVectorError(
                "Cannot build a state vector plot from an empty amplitude vector."
            )
        if not is_power_of_two(array.size):
            raise InvalidDimensionError(
                f"amplitude vector length {array.size} is not a power of two "
                "(a valid n-qubit state has exactly 2**n amplitudes)."
            )

        invalid_mask = np.isnan(array) | np.isinf(array)
        if np.any(invalid_mask):
            bad_indices = np.flatnonzero(invalid_mask).tolist()
            raise InvalidAmplitudeError(
                f"amplitudes contain NaN/Infinite value(s) at index/indices "
                f"{bad_indices}."
            )

        if not is_normalized(array, tol=tol):
            total_probability = float(np.sum(np.abs(array) ** 2))
            raise NonNormalizedStateError(
                f"amplitude vector of length {array.size} is not normalized: "
                f"sum(|amplitude|^2) = {total_probability!r}, expected 1.0 "
                f"(tolerance={tol!r})."
            )

        return array

    @classmethod
    def _validate_labels(
        cls, labels: Optional[Sequence[str]], expected_length: int, num_qubits: int
    ) -> Tuple[str, ...]:
        """Validate supplied labels, or generate default ones.

        Args:
            labels: The raw labels supplied by the caller, or ``None``.
            expected_length: Required number of labels (== number of
                amplitudes).
            num_qubits: Number of qubits, used to build default
                computational-basis labels.

        Returns:
            A tuple of exactly ``expected_length`` non-empty strings.

        Raises:
            LabelMismatchError: If ``labels`` is supplied but has the
                wrong length, or contains a non-string/empty entry.
        """
        if labels is None:
            return tuple(f"|{basis_label(i, num_qubits)}>" for i in range(expected_length))

        labels = list(labels)
        if len(labels) != expected_length:
            raise LabelMismatchError(
                f"Expected {expected_length} label(s) to match "
                f"{expected_length} amplitude value(s), got {len(labels)}."
            )

        for position, label in enumerate(labels):
            if not isinstance(label, str) or not label:
                raise LabelMismatchError(
                    f"Label at position {position} must be a non-empty "
                    f"string, got {label!r}."
                )

        return tuple(labels)

    def _validate_top_n(self, top_n: object) -> None:
        """Validate the ``top_n`` argument used by :meth:`entries`.

        Args:
            top_n: The raw value supplied by the caller.

        Raises:
            InvalidSelectionError: If ``top_n`` is not a positive
                integer, or exceeds :attr:`dimension`.
        """
        if isinstance(top_n, bool) or not isinstance(top_n, int):
            raise InvalidSelectionError(
                f"top_n must be an int, got {type(top_n).__name__}."
            )
        if top_n <= 0:
            raise InvalidSelectionError(f"top_n must be a positive integer, got {top_n}.")
        if top_n > self.dimension:
            raise InvalidSelectionError(
                f"top_n={top_n} exceeds the number of available states "
                f"({self.dimension}); omit top_n to return all of them."
            )

    # ---------------------------------------------------------------- #
    # Dunder methods
    # ---------------------------------------------------------------- #
    def __len__(self) -> int:
        """Return the Hilbert space dimension."""
        return self.dimension

    def __iter__(self):
        """Iterate over entries in original (unsorted) order."""
        return iter(self.entries(sort=False))

    def __repr__(self) -> str:
        label, probability = self.most_probable_state()
        return (
            f"StateVectorPlot(num_qubits={self.num_qubits}, "
            f"most_probable={label}={probability:.{self.precision}f})"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StateVectorPlot):
            return NotImplemented
        return self._labels == other._labels and np.allclose(
            self._amplitudes, other._amplitudes
        )
