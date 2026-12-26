"""histogram.py

Probability histogram generation and analysis for QuantumSim.

Purpose
-------
This module is the single place in QuantumSim where a measurement
probability distribution (over computational basis states) is turned
into something a UI, notebook, or API response can consume: a sorted /
filtered / precision-rounded list of ``(label, probability)`` entries,
descriptive statistics (mean, spread, entropy, ...), and JSON-safe
export dictionaries.

It does **not** compute quantum mechanics. It has no notion of gates,
circuits, or unitary evolution -- it only ever sees a finished
probability vector (already produced by the Born rule elsewhere) and
an optional set of labels. This mirrors the separation of concerns
already used by ``measurement.py`` ("measure, never build") and keeps
``statistics()`` here decoupled from ``QuantumSimulator.statistics()``,
which reports circuit-level metrics instead.

Features
--------
* Build a histogram from a :class:`~simulator.statevector.StateVector`,
  a raw probability sequence, or a ``{label: probability}`` mapping
  (e.g. the dict returned by ``QuantumSimulator.probabilities()``).
* Automatic computational-basis labels (``"|01>"`` style, matching
  :func:`simulator.utils.probability_distribution`) when no labels are
  supplied.
* Custom labels, with strict length/type validation.
* Sorting, Top-N truncation, and zero-probability filtering -- applied
  as independent, composable *views* over the underlying distribution,
  so the stored data is never mutated or re-validated on every call.
* Descriptive statistics: max/min/mean/standard deviation, Shannon
  entropy, non-zero state count, and the most/least probable state.
* Configurable decimal precision for display, kept separate from the
  full-precision values used internally for statistics.
* ``to_dict()`` / ``to_json()`` / ``from_dict()`` for frontend-friendly,
  backend-agnostic export (plain lists/floats -- no Matplotlib figures,
  no Plotly-specific structures), suitable for Plotly, Chart.js, or a
  React component to consume directly.

Dependencies
------------
* ``numpy`` -- vectorized probability arithmetic.
* :mod:`simulator.utils` -- reuses ``basis_label``,
  ``is_power_of_two``, ``validate_probability_distribution``, and
  ``entropy`` rather than re-implementing them, so the Born-rule /
  information-theoretic math lives in exactly one place.
* :mod:`simulator.statevector` -- ``StateVector.probabilities()`` is
  the typical source of the raw distribution.

Integration with ``simulator.py`` and ``statevector.py``
----------------------------------------------------------
* :meth:`Histogram.from_statevector` consumes a
  :class:`~simulator.statevector.StateVector` directly (e.g.
  ``QuantumSimulator.current_state()`` / ``QuantumSimulator.statevector()``),
  reusing its ``probabilities()`` method and ``num_qubits`` for label
  generation.
* :meth:`Histogram.from_probability_dict` consumes the
  ``Dict[str, float]`` shape already returned by
  ``QuantumSimulator.probabilities()`` (and by
  :func:`simulator.utils.probability_distribution`), so no adapter code
  is required to wire a running simulation into a histogram.
* This module intentionally does **not** import ``simulator.py``, to
  avoid a circular dependency; ``QuantumSimulator`` may import
  ``Histogram`` in the future without issue.

Typical usage example::

    from simulator.statevector import StateVector
    from simulator.histogram import Histogram

    state = StateVector.from_amplitudes([1, 0, 0, 1])  # Bell-like state
    hist = Histogram.from_statevector(state)

    for entry in hist.entries(sort=True, top_n=2):
        print(entry.label, entry.probability)

    print(hist.statistics().entropy)
    payload = hist.to_json(sort=True, filter_zero=True)
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from functools import cached_property
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from simulator.statevector import StateVector
from simulator.utils import (
    basis_label,
    entropy as shannon_entropy,
    is_power_of_two,
    validate_probability_distribution,
)

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


__all__ = [
    "Histogram",
    "HistogramEntry",
    "HistogramStatistics",
    "HistogramError",
    "EmptyDistributionError",
    "InvalidProbabilityError",
    "LabelMismatchError",
    "InvalidSelectionError",
]


# ==========================================================================
# Custom exceptions
# ==========================================================================
class HistogramError(Exception):
    """Base class for every exception raised by :mod:`histogram`.

    Catching just this one type is sufficient to cover every failure
    mode of :class:`Histogram` construction, validation, or export.
    """


class EmptyDistributionError(HistogramError):
    """Raised when a histogram is built from an empty probability vector."""


class InvalidProbabilityError(HistogramError):
    """Raised when probability values are missing, malformed, or invalid.

    Covers ``None`` input, non-numeric values, NaN/Infinity, negative
    probabilities, and vectors that do not sum to ``1`` within
    tolerance.
    """


class LabelMismatchError(HistogramError):
    """Raised when supplied labels are invalid or do not match the data.

    Covers ``None``/empty/non-string labels and a label count that does
    not match the number of probabilities.
    """


class InvalidSelectionError(HistogramError):
    """Raised when a requested view or index cannot be satisfied.

    Covers out-of-range basis indices and an invalid ``top_n`` (e.g.
    zero, negative, or larger than the number of states -- callers
    that want "as many as available" should omit ``top_n`` instead).
    """


# ==========================================================================
# Data structures
# ==========================================================================
@dataclass(frozen=True)
class HistogramEntry:
    """A single ``(basis state, probability)`` row of a histogram.

    Attributes:
        index: Position of this state in the original, unsorted
            probability vector (stable regardless of any sorting/
            filtering applied when the entry was produced).
        label: Display label for this state (e.g. ``"|01>"`` or a
            user-supplied custom label).
        probability: Measurement probability for this state, rounded
            to the requesting call's precision.
    """

    index: int
    label: str
    probability: float

    def to_dict(self) -> Dict[str, object]:
        """Serialize this entry into a JSON-safe dictionary.

        Returns:
            A dictionary with ``index``, ``label``, and ``probability``.
        """
        return {"index": self.index, "label": self.label, "probability": self.probability}


@dataclass(frozen=True)
class HistogramStatistics:
    """Descriptive statistics for a probability distribution.

    All values are computed from the full, unfiltered distribution
    stored on the owning :class:`Histogram` -- they are unaffected by
    any ``sort`` / ``top_n`` / ``filter_zero`` view applied elsewhere.

    Attributes:
        max_probability: Highest probability in the distribution.
        min_probability: Lowest probability in the distribution.
        mean_probability: Arithmetic mean of all probabilities.
        std_probability: Population standard deviation (``ddof=0``) of
            the probabilities.
        entropy_bits: Shannon entropy in bits (base 2). ``0`` for a
            perfectly deterministic outcome; ``log2(n)`` for a uniform
            distribution over ``n`` states.
        nonzero_count: Number of states with probability above the
            zero-tolerance threshold used when the histogram was built.
        total_states: Total number of basis states in the distribution
            (including zero-probability ones).
        most_probable_label: Label of the single most probable state.
        most_probable_probability: Probability of that state.
        least_probable_label: Label of the single least probable state.
        least_probable_probability: Probability of that state.
    """

    max_probability: float
    min_probability: float
    mean_probability: float
    std_probability: float
    entropy_bits: float
    nonzero_count: int
    total_states: int
    most_probable_label: str
    most_probable_probability: float
    least_probable_label: str
    least_probable_probability: float

    def to_dict(self) -> Dict[str, object]:
        """Serialize these statistics into a JSON-safe dictionary.

        Returns:
            A flat dictionary of all statistic fields.
        """
        return {
            "max_probability": self.max_probability,
            "min_probability": self.min_probability,
            "mean_probability": self.mean_probability,
            "std_probability": self.std_probability,
            "entropy_bits": self.entropy_bits,
            "nonzero_count": self.nonzero_count,
            "total_states": self.total_states,
            "most_probable_label": self.most_probable_label,
            "most_probable_probability": self.most_probable_probability,
            "least_probable_label": self.least_probable_label,
            "least_probable_probability": self.least_probable_probability,
        }


# ==========================================================================
# Histogram
# ==========================================================================
class Histogram:
    """An immutable probability histogram over computational basis states.

    A :class:`Histogram` wraps a validated, normalized probability
    vector together with a matching set of labels. Once constructed, it
    never mutates its underlying data -- sorting, Top-N truncation, and
    zero-probability filtering are all read-only *views* produced by
    :meth:`entries` / :meth:`to_dict`, so the same histogram can be
    rendered multiple ways without rebuilding or re-validating it.

    Attributes:
        precision: Default number of decimal places used when rounding
            probabilities for display (does not affect the internal,
            full-precision values used for :meth:`statistics`).
    """

    #: Probabilities at or below this value are treated as exactly
    #: zero for the purposes of :meth:`entries`'s ``filter_zero`` option
    #: and :class:`HistogramStatistics`'s ``nonzero_count``.
    ZERO_TOLERANCE: float = 1e-12

    def __init__(
        self,
        probabilities: Sequence[float],
        labels: Optional[Sequence[str]] = None,
        *,
        precision: int = 6,
    ) -> None:
        """Build and validate a histogram from raw probability data.

        Args:
            probabilities: A non-empty sequence of real, finite,
                non-negative probabilities that sum to ``1`` (within
                tolerance). Not required to have a power-of-two length
                -- arbitrary discrete distributions are supported.
            labels: Optional display labels, one per probability, in
                the same order. If omitted, labels are generated
                automatically: computational-basis ket notation (e.g.
                ``"|01>"``) when ``len(probabilities)`` is a power of
                two, otherwise plain zero-padded indices (e.g.
                ``"state_0"``).
            precision: Default number of decimal places used when
                rounding probabilities for display. Must be a
                non-negative integer.

        Raises:
            EmptyDistributionError: If ``probabilities`` is empty.
            InvalidProbabilityError: If ``probabilities`` is ``None``,
                contains non-numeric/NaN/infinite/negative values, or
                does not sum to ``1`` within tolerance.
            LabelMismatchError: If ``labels`` is supplied but contains
                non-string/empty entries or does not match
                ``len(probabilities)``.
            ValueError: If ``precision`` is negative.
        """
        if precision < 0:
            raise ValueError(f"precision must be >= 0, got {precision}.")

        self._probabilities: np.ndarray = self._validate_probabilities(probabilities)
        self._labels: Tuple[str, ...] = self._validate_labels(labels, self._probabilities.size)
        self.precision: int = precision

        logger.debug(
            "Histogram built with %d state(s), precision=%d.",
            self._probabilities.size,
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
    ) -> "Histogram":
        """Build a histogram directly from a :class:`StateVector`.

        Args:
            state: The quantum state to derive measurement
                probabilities from, via :meth:`StateVector.probabilities`.
            labels: Optional custom labels; defaults to computational
                basis ket notation (e.g. ``"|01>"``) derived from
                ``state.num_qubits``.
            precision: Default display precision (see :meth:`__init__`).

        Returns:
            A new :class:`Histogram`.

        Raises:
            TypeError: If ``state`` is not a :class:`StateVector`.
            InvalidProbabilityError: If the state's probabilities are
                somehow invalid (should not occur for a valid
                :class:`StateVector`).
            LabelMismatchError: If custom ``labels`` don't match the
                state's dimension.
        """
        if not isinstance(state, StateVector):
            raise TypeError(f"Expected a StateVector, got {type(state).__name__}.")

        default_labels = labels
        if default_labels is None:
            default_labels = [
                f"|{basis_label(index, state.num_qubits)}>"
                for index in range(state.dimension)
            ]
        return cls(state.probabilities(), default_labels, precision=precision)

    @classmethod
    def from_probability_dict(
        cls, distribution: Mapping[str, float], *, precision: int = 6
    ) -> "Histogram":
        """Build a histogram from a ``{label: probability}`` mapping.

        This is the natural entry point for
        ``QuantumSimulator.probabilities()`` and
        :func:`simulator.utils.probability_distribution`, both of which
        already return this shape.

        Args:
            distribution: An ordered (or plain) mapping from label to
                probability. Insertion order is preserved for the
                resulting histogram's ``index`` values.
            precision: Default display precision (see :meth:`__init__`).

        Returns:
            A new :class:`Histogram`.

        Raises:
            EmptyDistributionError: If ``distribution`` is empty.
            InvalidProbabilityError: If ``distribution`` is ``None`` or
                contains invalid probability values.
        """
        if distribution is None:
            raise InvalidProbabilityError("distribution must not be None.")
        return cls(list(distribution.values()), list(distribution.keys()), precision=precision)

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "Histogram":
        """Reconstruct a histogram previously serialized with :meth:`to_dict`.

        Args:
            data: A mapping containing at least a ``"probabilities"``
                key (list of floats) and, optionally, a ``"labels"``
                key (list of strings) and a ``"precision"`` key (int).
                Also accepts the alternative ``"entries"`` shape (a
                list of ``{"label": ..., "probability": ...}``
                mappings, as produced by
                ``[e.to_dict() for e in histogram.entries()]``).

        Returns:
            A new :class:`Histogram` reconstructed from ``data``.

        Raises:
            HistogramError: If ``data`` does not contain a recognizable
                probability payload.
            InvalidProbabilityError: If the recovered probabilities are
                invalid.
            LabelMismatchError: If the recovered labels are invalid.
        """
        if data is None:
            raise HistogramError("data must not be None.")

        if "probabilities" in data:
            probabilities = data["probabilities"]
            labels = data.get("labels")
        elif "entries" in data:
            entries = list(data["entries"])
            probabilities = [entry["probability"] for entry in entries]
            labels = [entry["label"] for entry in entries]
        else:
            raise HistogramError(
                "data must contain a 'probabilities' key (with an "
                "optional 'labels' key) or an 'entries' key; got keys "
                f"{sorted(data.keys())!r}."
            )

        precision = int(data.get("precision", 6)) if hasattr(data, "get") else 6
        return cls(probabilities, labels, precision=precision)

    # ---------------------------------------------------------------- #
    # Properties
    # ---------------------------------------------------------------- #
    @property
    def probabilities(self) -> np.ndarray:
        """Return a copy of the full-precision probability array.

        Returns:
            A NumPy array of shape ``(num_states,)``. A copy is
            returned so callers cannot mutate the histogram's internal
            state.
        """
        return self._probabilities.copy()

    @property
    def labels(self) -> Tuple[str, ...]:
        """Return the display labels, in the original (unsorted) order."""
        return self._labels

    @property
    def num_states(self) -> int:
        """Return the number of basis states represented by this histogram."""
        return self._probabilities.size

    @cached_property
    def _descending_order(self) -> np.ndarray:
        """Return indices that sort ``self._probabilities`` descending.

        Cached because sorting is the common case for both
        :meth:`entries` and :meth:`to_dict`, and the underlying data
        never changes after construction.
        """
        # A stable sort keeps ties in their original (index) order,
        # which makes output deterministic and easy to test.
        return np.argsort(self._probabilities, kind="stable")[::-1]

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
    ) -> List[HistogramEntry]:
        """Return the distribution as a list of display-ready entries.

        Sorting, truncation, and filtering are independent, composable
        options applied to a read-only view -- the histogram's own
        stored data is never modified.

        Args:
            sort: If ``True``, entries are returned in descending
                probability order (ties broken by original index).
                Implied automatically when ``top_n`` is given.
            top_n: If given, return at most this many entries (the most
                probable ones). Must be a positive integer.
            filter_zero: If ``True``, omit states whose probability is
                at or below :attr:`ZERO_TOLERANCE`.
            precision: Decimal places to round displayed probabilities
                to. Defaults to :attr:`precision`.

        Returns:
            A list of :class:`HistogramEntry` in the requested order.

        Raises:
            InvalidSelectionError: If ``top_n`` is not a positive
                integer, or exceeds :attr:`num_states`.
        """
        effective_precision = self.precision if precision is None else precision
        if effective_precision < 0:
            raise ValueError(f"precision must be >= 0, got {effective_precision}.")

        if top_n is not None:
            self._validate_top_n(top_n)
            sort = True

        indices = self._descending_order if sort else np.arange(self.num_states)

        entries = [
            HistogramEntry(
                index=int(index),
                label=self._labels[index],
                probability=round(float(self._probabilities[index]), effective_precision),
            )
            for index in indices
            if not filter_zero or self._probabilities[index] > self.ZERO_TOLERANCE
        ]

        if top_n is not None:
            entries = entries[:top_n]

        logger.debug(
            "entries(sort=%s, top_n=%s, filter_zero=%s) -> %d entries.",
            sort, top_n, filter_zero, len(entries),
        )
        return entries

    def entry_at(self, index: int) -> HistogramEntry:
        """Return the entry for a single basis state, by original index.

        Args:
            index: Position in the original (unsorted) distribution.

        Returns:
            The :class:`HistogramEntry` for ``index``.

        Raises:
            InvalidSelectionError: If ``index`` is out of range.
        """
        if not isinstance(index, (int, np.integer)) or not (0 <= index < self.num_states):
            raise InvalidSelectionError(
                f"index must be an int in [0, {self.num_states}), got {index!r}."
            )
        return HistogramEntry(
            index=int(index),
            label=self._labels[index],
            probability=round(float(self._probabilities[index]), self.precision),
        )

    # ---------------------------------------------------------------- #
    # Statistics
    # ---------------------------------------------------------------- #
    @cached_property
    def _statistics(self) -> HistogramStatistics:
        """Compute (and cache) descriptive statistics for this histogram."""
        probs = self._probabilities
        most_idx = int(np.argmax(probs))
        least_idx = int(np.argmin(probs))
        nonzero = int(np.count_nonzero(probs > self.ZERO_TOLERANCE))

        return HistogramStatistics(
            max_probability=float(np.max(probs)),
            min_probability=float(np.min(probs)),
            mean_probability=float(np.mean(probs)),
            std_probability=float(np.std(probs)),
            entropy_bits=shannon_entropy(probs, base=2.0),
            nonzero_count=nonzero,
            total_states=self.num_states,
            most_probable_label=self._labels[most_idx],
            most_probable_probability=float(probs[most_idx]),
            least_probable_label=self._labels[least_idx],
            least_probable_probability=float(probs[least_idx]),
        )

    def statistics(self) -> HistogramStatistics:
        """Return descriptive statistics for the full distribution.

        Computed once and cached; always reflects the complete,
        unfiltered distribution regardless of any view previously
        requested from :meth:`entries`.

        Returns:
            A :class:`HistogramStatistics` instance.
        """
        return self._statistics

    # Convenience scalar accessors (thin wrappers over `statistics()`,
    # provided so callers who only need one number don't have to build
    # the full HistogramStatistics dataclass themselves).
    def max_probability(self) -> float:
        """Return the highest probability in the distribution."""
        return self._statistics.max_probability

    def min_probability(self) -> float:
        """Return the lowest probability in the distribution."""
        return self._statistics.min_probability

    def mean_probability(self) -> float:
        """Return the arithmetic mean probability across all states."""
        return self._statistics.mean_probability

    def std_probability(self) -> float:
        """Return the population standard deviation of the probabilities."""
        return self._statistics.std_probability

    def entropy(self, base: float = 2.0) -> float:
        """Return the Shannon entropy of the distribution.

        Args:
            base: Logarithm base. Defaults to ``2`` (bits). Use
                ``math.e`` for nats.

        Returns:
            The Shannon entropy, in the requested base.
        """
        if base == 2.0:
            return self._statistics.entropy_bits
        return shannon_entropy(self._probabilities, base=base)

    def nonzero_count(self) -> int:
        """Return the number of states with non-negligible probability."""
        return self._statistics.nonzero_count

    def most_probable_state(self) -> Tuple[str, float]:
        """Return the ``(label, probability)`` of the most probable state."""
        stats = self._statistics
        return stats.most_probable_label, stats.most_probable_probability

    def least_probable_state(self) -> Tuple[str, float]:
        """Return the ``(label, probability)`` of the least probable state."""
        stats = self._statistics
        return stats.least_probable_label, stats.least_probable_probability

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
        """Export this histogram as a JSON-safe, frontend-friendly dictionary.

        The output uses only plain lists/floats/ints/strings (no
        backend-specific plotting objects), so it can be handed
        directly to Plotly (``{"x": labels, "y": probabilities}``),
        Chart.js, or a React component.

        Args:
            sort: See :meth:`entries`.
            top_n: See :meth:`entries`. Note this truncates the
                ``labels``/``probabilities``/``entries`` arrays, but
                ``statistics`` always reflects the full distribution.
            filter_zero: See :meth:`entries`.
            precision: See :meth:`entries`.

        Returns:
            A dictionary with ``labels``, ``probabilities``,
            ``entries``, ``statistics``, and ``metadata`` keys.

        Raises:
            InvalidSelectionError: If ``top_n`` is invalid (see
                :meth:`entries`).
        """
        view = self.entries(sort=sort, top_n=top_n, filter_zero=filter_zero, precision=precision)
        return {
            "labels": [entry.label for entry in view],
            "probabilities": [entry.probability for entry in view],
            "entries": [entry.to_dict() for entry in view],
            "statistics": self.statistics().to_dict(),
            "metadata": {
                "num_states": self.num_states,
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
        """Export this histogram as a JSON string.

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
    def _validate_probabilities(probabilities: Optional[Sequence[float]]) -> np.ndarray:
        """Validate and normalize raw probability input into a float array.

        Args:
            probabilities: The raw sequence supplied by the caller.

        Returns:
            A 1-D ``float64`` NumPy array.

        Raises:
            InvalidProbabilityError: If ``probabilities`` is ``None``
                or cannot be interpreted as a finite, non-negative,
                normalized probability vector.
            EmptyDistributionError: If ``probabilities`` is empty.
        """
        if probabilities is None:
            raise InvalidProbabilityError("probabilities must not be None.")

        try:
            array = np.asarray(list(probabilities), dtype=float)
        except (TypeError, ValueError) as exc:
            raise InvalidProbabilityError(
                f"probabilities must contain only real numbers: {exc}"
            ) from exc

        if array.ndim != 1:
            raise InvalidProbabilityError(
                f"probabilities must be one-dimensional, got shape {array.shape}."
            )
        if array.size == 0:
            raise EmptyDistributionError(
                "Cannot build a histogram from an empty probability vector."
            )

        try:
            validate_probability_distribution(array)
        except ValueError as exc:
            raise InvalidProbabilityError(
                f"Invalid probability distribution of length {array.size}: {exc}"
            ) from exc

        return array

    @classmethod
    def _validate_labels(
        cls, labels: Optional[Sequence[str]], expected_length: int
    ) -> Tuple[str, ...]:
        """Validate supplied labels, or generate default ones.

        Args:
            labels: The raw labels supplied by the caller, or ``None``.
            expected_length: Required number of labels (== number of
                probabilities).

        Returns:
            A tuple of exactly ``expected_length`` non-empty strings.

        Raises:
            LabelMismatchError: If ``labels`` is supplied but has the
                wrong length, or contains a non-string/empty entry.
        """
        if labels is None:
            return cls._default_labels(expected_length)

        labels = list(labels)
        if len(labels) != expected_length:
            raise LabelMismatchError(
                f"Expected {expected_length} label(s) to match "
                f"{expected_length} probability value(s), got {len(labels)}."
            )

        for position, label in enumerate(labels):
            if not isinstance(label, str) or not label:
                raise LabelMismatchError(
                    f"Label at position {position} must be a non-empty "
                    f"string, got {label!r}."
                )

        return tuple(labels)

    @staticmethod
    def _default_labels(num_states: int) -> Tuple[str, ...]:
        """Generate default labels for ``num_states`` basis states.

        Uses computational-basis ket notation (e.g. ``"|01>"``, matching
        :func:`simulator.utils.probability_distribution`) when
        ``num_states`` is a power of two -- i.e. when the distribution
        plausibly represents a full n-qubit register. Falls back to
        plain zero-padded indices otherwise (e.g. for an arbitrary /
        non-quantum discrete distribution).

        Args:
            num_states: Number of basis states to label.

        Returns:
            A tuple of ``num_states`` labels.
        """
        if is_power_of_two(num_states):
            num_qubits = int(np.log2(num_states))
            return tuple(f"|{basis_label(i, num_qubits)}>" for i in range(num_states))

        width = len(str(num_states - 1))
        return tuple(f"state_{i:0{width}d}" for i in range(num_states))

    def _validate_top_n(self, top_n: object) -> None:
        """Validate the ``top_n`` argument used by :meth:`entries`.

        Args:
            top_n: The raw value supplied by the caller.

        Raises:
            InvalidSelectionError: If ``top_n`` is not a positive
                integer, or exceeds :attr:`num_states`.
        """
        if isinstance(top_n, bool) or not isinstance(top_n, int):
            raise InvalidSelectionError(
                f"top_n must be an int, got {type(top_n).__name__}."
            )
        if top_n <= 0:
            raise InvalidSelectionError(f"top_n must be a positive integer, got {top_n}.")
        if top_n > self.num_states:
            raise InvalidSelectionError(
                f"top_n={top_n} exceeds the number of available states "
                f"({self.num_states}); omit top_n to return all of them."
            )

    # ---------------------------------------------------------------- #
    # Dunder methods
    # ---------------------------------------------------------------- #
    def __len__(self) -> int:
        """Return the number of basis states in this histogram."""
        return self.num_states

    def __iter__(self):
        """Iterate over entries in original (unsorted) order."""
        return iter(self.entries(sort=False))

    def __repr__(self) -> str:
        label, probability = self.most_probable_state()
        return (
            f"Histogram(num_states={self.num_states}, "
            f"most_probable={label}={probability:.{self.precision}f})"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Histogram):
            return NotImplemented
        return self._labels == other._labels and np.allclose(
            self._probabilities, other._probabilities
        )
