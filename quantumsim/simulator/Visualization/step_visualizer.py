"""step_visualizer.py

Step-by-step execution visualization for QuantumSim.

Purpose
-------
Where :mod:`simulator.histogram` and :mod:`simulator.statevectorplot` turn a
*single* quantum state into display-ready data, this module turns an entire
*execution history* -- the ordered sequence of gates applied while running a
circuit -- into the same kind of display-ready data, one step at a time.

``QuantumSimulator.history()`` already returns a JSON-safe list of per-step
dictionaries (see ``simulator.simulator.HistoryEntry``). :class:`StepVisualizer`
consumes that list (or anything shaped like it -- see "Duck typing" below),
validates it, and layers step-lookup, gate-usage analysis, amplitude-diffing,
and frontend-friendly timeline export on top, without ever touching the
underlying gate mathematics itself.

Like its siblings, this module contains **no quantum mechanics of its own**:
it never applies a gate or evolves a state. It only ever sees finished,
already-computed state vector snapshots (produced elsewhere, by
``simulator.py`` / ``gate_engine.py`` / ``statevector.py``) and turns them
into plain numbers and structures a UI can render.

Features
--------
* Build a visualizer from a raw execution history (list of dicts or
  dict-like/attribute-like records -- see "Duck typing"), or directly from a
  live simulator via :meth:`StepVisualizer.from_simulator`.
* Thorough input validation with descriptive, context-rich custom
  exceptions (step index, gate name, and qubit indices are included in
  every validation error message where relevant).
* Per-step probability distributions, amplitude/phase plots
  (:class:`~simulator.statevectorplot.StateVectorPlot`), histograms
  (:class:`~simulator.histogram.Histogram`), and single-qubit Bloch-sphere
  coordinates -- all computed lazily and cached, so building a visualizer
  over a long history stays cheap until a particular view is requested.
* A structured, ordered execution :meth:`~StepVisualizer.timeline` --
  step number, gate, parameters, target/control qubits, state vector,
  probabilities, and (when supplied) timestamp/duration -- suitable for
  driving an animated playback UI.
* Analysis helpers: :meth:`~StepVisualizer.total_steps`,
  :meth:`~StepVisualizer.initial_state`, :meth:`~StepVisualizer.final_state`,
  :meth:`~StepVisualizer.step_at`, :meth:`~StepVisualizer.gate_usage_summary`,
  :meth:`~StepVisualizer.execution_summary`, and
  :meth:`~StepVisualizer.amplitude_changes` (which basis-state probabilities
  moved the most between two steps).
* ``to_dict()`` / ``to_json()`` / ``from_dict()`` for frontend-friendly
  export -- plain lists/dicts/floats, no backend-specific plotting
  objects -- suitable for Plotly, Chart.js, Three.js, or a React component.

Duck typing
-----------
Mirroring the defensive, shape-agnostic style already used by
``simulator.py`` for circuits (see its ``_extract_operations`` /
``_normalize_operation``), :class:`StepVisualizer` does not require a
specific class for history entries. Each entry may be:

* A ``dict`` (exactly what ``QuantumSimulator.history()`` returns), with
  keys ``step``, ``gate``, ``targets``, ``controls`` (optional),
  ``statevector``, ``params``/``theta`` (optional), ``timestamp``
  (optional), and ``duration_seconds`` (optional); or
* Any object exposing the same information as attributes (e.g. a
  ``simulator.simulator.HistoryEntry`` instance, before ``.to_dict()`` is
  called).

The ``statevector`` field may itself be a
:class:`~simulator.statevector.StateVector`, a serialized dict (as produced
by ``StateVector.to_dict()``), or a raw sequence of complex amplitudes.

Dependencies
------------
* ``numpy`` -- vectorized amplitude arithmetic (via ``StateVector``).
* :mod:`simulator.statevector` -- the source of truth for quantum state
  data; this module never re-derives amplitude math itself.
* :mod:`simulator.statevectorplot` -- reused for per-step amplitude/phase
  views rather than re-implementing that logic here.
* :mod:`simulator.histogram` -- reused for per-step probability-histogram
  views.
* :mod:`simulator.utils` -- reused for basis labels and probability-
  distribution computation, so that math lives in exactly one place.

Integration with ``simulator.py``
----------------------------------
:meth:`StepVisualizer.from_simulator` accepts anything exposing
``.history()`` (and, ideally, ``.num_qubits``) -- in particular a live
``simulator.simulator.QuantumSimulator`` -- without hard-importing that
class, to avoid a circular dependency (``simulator.py`` may grow to import
this module in the future without issue).

Extension points (documented, not implemented here)
----------------------------------------------------
The read-only, immutable design keeps the door open for, without requiring
changes to this module:

* Animated circuit playback / step rewind-forward / speed control -- a
  caller can already drive this today by walking :attr:`StepVisualizer.steps`
  (or :meth:`StepVisualizer.timeline`) at whatever cadence a UI wants; no
  internal state needs to change to support "current step" navigation.
* Side-by-side circuit comparison -- two :class:`StepVisualizer` instances
  can already be diffed step-for-step by a caller using
  :meth:`StepVisualizer.step_at` and :meth:`StepVisualizer.amplitude_changes`
  on each; a future ``compare()`` helper could formalize this.
* Full quantum-state-evolution animation (interpolating between steps) --
  would consume the same per-step :class:`~simulator.statevector.StateVector`
  snapshots already exposed here.
* AI-generated natural-language explanations for each step -- would consume
  :meth:`StepVisualizer.timeline` (or a single :class:`StepRecord`) as its
  input and attach an additional ``explanation`` field per step; nothing
  here needs to change to support that.

Typical usage example::

    from simulator.simulator import QuantumSimulator
    from simulator.step_visualizer import StepVisualizer

    sim = QuantumSimulator(2)
    sim.load_circuit([("H", (0,)), ("CNOT", (0, 1))])
    sim.run()

    viz = StepVisualizer.from_simulator(sim)
    print(viz.total_steps)                  # 2
    print(viz.gate_usage_summary().gate_counts)  # {'H': 1, 'CNOT': 1}
    payload = viz.to_json(include_histogram=True)
"""
from __future__ import annotations

import json
import logging
from collections import Counter
from dataclasses import dataclass, field
from numbers import Real
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from simulator.Visualization.histogram import Histogram
from simulator.statevector import StateVector
from simulator.Visualization.statevectorplot import StateVectorPlot
from simulator.utils import basis_label, probability_distribution

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


__all__ = [
    "StepVisualizer",
    "StepRecord",
    "GateUsageSummary",
    "ExecutionSummary",
    "AmplitudeChange",
    "StepVisualizerError",
    "EmptyHistoryError",
    "InvalidHistoryEntryError",
    "InvalidStateVectorError",
    "InvalidGateError",
    "InvalidQubitError",
    "StepOrderError",
    "InvalidProbabilityError",
    "StepNotFoundError",
]


# ==========================================================================
# Custom exceptions
# ==========================================================================
class StepVisualizerError(Exception):
    """Base class for every exception raised by :mod:`step_visualizer`.

    Catching just this one type is sufficient to cover every failure mode
    of :class:`StepVisualizer` construction, validation, lookup, or export.
    """


class EmptyHistoryError(StepVisualizerError):
    """Raised when a visualizer is built from an empty execution history.

    Only raised when the caller has not explicitly opted in to an empty
    history via ``allow_empty=True`` (see :class:`StepVisualizer`).
    """


class InvalidHistoryEntryError(StepVisualizerError):
    """Raised when a history entry is ``None``, malformed, or of an
    unsupported type (neither a mapping nor an attribute-bearing object).
    """


class InvalidStateVectorError(StepVisualizerError):
    """Raised when a step's state vector is missing, malformed, or invalid.

    Covers ``None`` state vectors, non-power-of-two lengths, NaN/Infinity
    amplitudes, and all-zero (non-normalizable) amplitude vectors.
    """


class InvalidGateError(StepVisualizerError):
    """Raised when a step is missing a gate name, or the name is empty."""


class InvalidQubitError(StepVisualizerError):
    """Raised when target/control qubit information is missing or invalid.

    Covers missing target qubits, non-integer qubit indices, and
    target/control qubit overlap within a single step.
    """


class StepOrderError(StepVisualizerError):
    """Raised when step numbers in a history are not strictly increasing."""


class InvalidProbabilityError(StepVisualizerError):
    """Raised when explicit probability values on a step are invalid.

    Covers negative probabilities, probabilities outside ``[0, 1]``, and a
    distribution that does not sum to ``1`` within tolerance.
    """


class StepNotFoundError(StepVisualizerError):
    """Raised when a requested step number does not exist in the history."""


# ==========================================================================
# Duck-typed field extraction (mirrors simulator.py's `_get_attr`)
# ==========================================================================
_MISSING = object()


def _get_field(source: object, *names: str, default: object = _MISSING) -> object:
    """Fetch the first present value among several possible representations.

    Supports plain attributes and mapping keys, so callers do not need to
    know in advance whether a history entry is dict-based or object-based.

    Args:
        source: The mapping or attribute-bearing object to search.
        *names: Candidate key/attribute names to try, in priority order.
        default: Value returned if none of ``names`` are found. If left as
            the internal sentinel, the caller's own ``default`` handling
            (if any) governs; otherwise ``_MISSING`` is returned.

    Returns:
        The first found value, or ``default`` (possibly ``_MISSING``).
    """
    for name in names:
        if isinstance(source, Mapping):
            if name in source:
                return source[name]
        elif hasattr(source, name):
            return getattr(source, name)
    return default


def _coerce_qubit_tuple(values: Any, *, field_name: str, step_number: object) -> Tuple[int, ...]:
    """Coerce an iterable of qubit-like values into a tuple of ``int``.

    Args:
        values: The raw values to coerce (e.g. ``[0, 1]`` or ``(np.int64(0),)``).
        field_name: Name of the field being coerced (``"targets"`` or
            ``"controls"``), used only for error messages.
        step_number: Step number (or best-effort identifier) of the owning
            entry, used only for error messages.

    Returns:
        A tuple of plain Python ``int`` values.

    Raises:
        InvalidQubitError: If ``values`` is not iterable, or any value
            cannot be interpreted as a non-negative integer qubit index.
    """
    if values is None:
        values = ()
    try:
        iterator = list(values)
    except TypeError as exc:
        raise InvalidQubitError(
            f"Step {step_number}: '{field_name}' must be an iterable of "
            f"qubit indices, got {type(values).__name__}."
        ) from exc

    result: List[int] = []
    for value in iterator:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise InvalidQubitError(
                f"Step {step_number}: '{field_name}' must contain only "
                f"integer qubit indices, got {value!r} ({type(value).__name__})."
            )
        if int(value) < 0:
            raise InvalidQubitError(
                f"Step {step_number}: '{field_name}' contains a negative "
                f"qubit index ({int(value)})."
            )
        result.append(int(value))
    return tuple(result)


# ==========================================================================
# Data structures
# ==========================================================================
@dataclass(frozen=True)
class StepRecord:
    """A single, normalized, immutable record of one executed circuit step.

    Attributes:
        step: 1-based step number (matches the position of this entry in
            the originating history, not necessarily its position in any
            filtered view).
        gate: Symbol/name of the gate that was applied (e.g. ``"H"``,
            ``"CNOT"``, ``"RX"``).
        targets: Target qubit indices for this operation.
        controls: Control qubit indices for this operation (may be empty).
        statevector: A snapshot of the quantum state immediately after this
            operation was applied. Callers that need to mutate a copy
            should use ``statevector.copy()``; :class:`StepRecord` never
            mutates its own snapshot.
        params: Gate parameters, if any (e.g. ``{"theta": 1.5708}`` for a
            parameterized rotation gate). Empty for non-parameterized gates.
        timestamp: Optional wall-clock time (seconds since epoch, or any
            caller-defined reference) at which this step was executed.
        duration_seconds: Optional wall-clock duration of this step's
            execution, if the caller measured it.
    """

    step: int
    gate: str
    targets: Tuple[int, ...]
    controls: Tuple[int, ...] = field(default_factory=tuple)
    statevector: StateVector = field(default=None)  # type: ignore[assignment]
    params: Mapping[str, Any] = field(default_factory=dict)
    timestamp: Optional[float] = None
    duration_seconds: Optional[float] = None

    @property
    def qubits(self) -> Tuple[int, ...]:
        """Full ordered qubit list (controls then targets)."""
        return self.controls + self.targets

    @property
    def is_multi_qubit(self) -> bool:
        """Whether this step's operation acts on more than one qubit."""
        return len(self.qubits) > 1

    def probabilities(self, *, precision: Optional[int] = None) -> Dict[str, float]:
        """Compute this step's measurement probability distribution.

        Recomputed on every call (callers wanting caching across many
        steps should go through :meth:`StepVisualizer.step_probabilities`
        instead, which memoizes per step number).

        Args:
            precision: If given, round each probability to this many
                decimal places.

        Returns:
            An ordered mapping from ket labels (e.g. ``"|01>"``) to
            probabilities.
        """
        probs = probability_distribution(self.statevector.amplitudes)
        if precision is None:
            return dict(probs)
        return {label: round(value, precision) for label, value in probs.items()}

    def to_dict(self, *, precision: Optional[int] = None) -> Dict[str, Any]:
        """Serialize this step into a JSON-safe, frontend-friendly dictionary.

        Args:
            precision: If given, round probability values to this many
                decimal places.

        Returns:
            A dictionary with ``step``, ``gate``, ``params``, ``targets``,
            ``controls``, ``statevector``, and ``probabilities`` keys.
        """
        return {
            "step": self.step,
            "gate": self.gate,
            "params": dict(self.params),
            "targets": list(self.targets),
            "controls": list(self.controls),
            "statevector": self.statevector.to_dict(),
            "probabilities": self.probabilities(precision=precision),
            "timestamp": self.timestamp,
            "duration_seconds": self.duration_seconds,
        }


@dataclass(frozen=True)
class GateUsageSummary:
    """Aggregate statistics on which gates were used across a history.

    Attributes:
        gate_counts: Mapping from gate symbol to the number of times it
            appears in the history.
        total_steps: Total number of steps the summary was computed over.
        unique_gate_count: Number of distinct gate symbols used.
        most_common_gate: Symbol of the most frequently used gate, or
            ``None`` if there are no steps.
        most_common_gate_count: Occurrence count of ``most_common_gate``
            (``0`` if there are no steps).
    """

    gate_counts: Mapping[str, int]
    total_steps: int
    unique_gate_count: int
    most_common_gate: Optional[str]
    most_common_gate_count: int

    @classmethod
    def from_steps(cls, steps: Sequence[StepRecord]) -> "GateUsageSummary":
        """Compute a :class:`GateUsageSummary` from a sequence of steps.

        Args:
            steps: The steps to summarize.

        Returns:
            The computed summary (all-zero/empty fields if ``steps`` is
            empty).
        """
        counts: Counter[str] = Counter(step.gate for step in steps)
        if not counts:
            return cls(
                gate_counts={},
                total_steps=0,
                unique_gate_count=0,
                most_common_gate=None,
                most_common_gate_count=0,
            )
        gate, count = counts.most_common(1)[0]
        return cls(
            gate_counts=dict(counts),
            total_steps=len(steps),
            unique_gate_count=len(counts),
            most_common_gate=gate,
            most_common_gate_count=count,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize this summary into a JSON-safe dictionary."""
        return {
            "gate_counts": dict(self.gate_counts),
            "total_steps": self.total_steps,
            "unique_gate_count": self.unique_gate_count,
            "most_common_gate": self.most_common_gate,
            "most_common_gate_count": self.most_common_gate_count,
        }


@dataclass(frozen=True)
class AmplitudeChange:
    """One basis state's probability change between two steps.

    Attributes:
        index: Position of this basis state in the amplitude vector.
        label: Display label for this state (e.g. ``"|01>"``).
        before_probability: Probability of this state at the earlier step.
        after_probability: Probability of this state at the later step.
        delta_probability: ``after_probability - before_probability``.
    """

    index: int
    label: str
    before_probability: float
    after_probability: float
    delta_probability: float

    def to_dict(self) -> Dict[str, Any]:
        """Serialize this change into a JSON-safe dictionary."""
        return {
            "index": self.index,
            "label": self.label,
            "before_probability": self.before_probability,
            "after_probability": self.after_probability,
            "delta_probability": self.delta_probability,
        }


@dataclass(frozen=True)
class ExecutionSummary:
    """A single, top-level summary of an entire execution history.

    Attributes:
        num_qubits: Size of the qubit register the history was recorded on.
        total_steps: Total number of executed steps.
        qubits_touched: Sorted tuple of every qubit index referenced (as a
            target or control) anywhere in the history.
        gate_usage: Nested :class:`GateUsageSummary`.
        total_duration_seconds: Sum of every step's ``duration_seconds``,
            or ``None`` if no step recorded a duration.
        has_timestamps: Whether every step carries a ``timestamp``.
        has_durations: Whether every step carries a ``duration_seconds``.
    """

    num_qubits: int
    total_steps: int
    qubits_touched: Tuple[int, ...]
    gate_usage: GateUsageSummary
    total_duration_seconds: Optional[float]
    has_timestamps: bool
    has_durations: bool

    def to_dict(self) -> Dict[str, Any]:
        """Serialize this summary into a JSON-safe dictionary."""
        return {
            "num_qubits": self.num_qubits,
            "total_steps": self.total_steps,
            "qubits_touched": list(self.qubits_touched),
            "gate_usage": self.gate_usage.to_dict(),
            "total_duration_seconds": self.total_duration_seconds,
            "has_timestamps": self.has_timestamps,
            "has_durations": self.has_durations,
        }


# ==========================================================================
# StepVisualizer
# ==========================================================================
class StepVisualizer:
    """An immutable, display-ready view of a quantum circuit execution history.

    A :class:`StepVisualizer` wraps a validated, normalized sequence of
    :class:`StepRecord` objects. Once constructed, it never mutates its
    underlying data -- per-step probability/histogram/plot/Bloch views and
    the overall :meth:`timeline` are all read-only, lazily-computed and
    cached, so the same visualizer can be queried or re-exported many times
    without recomputation.

    Attributes:
        precision: Default number of decimal places used when rounding
            values for display.
    """

    #: Default precision used by every method's ``precision`` parameter
    #: when the caller does not override it.
    DEFAULT_PRECISION: int = 6

    #: Default tolerance used by :meth:`amplitude_changes` when deciding
    #: whether a probability moved enough to count as "changed".
    CHANGE_TOLERANCE: float = 1e-9

    def __init__(
        self,
        history: Optional[Sequence[object]],
        *,
        num_qubits: Optional[int] = None,
        initial_state: Optional[StateVector] = None,
        precision: int = DEFAULT_PRECISION,
        allow_empty: bool = False,
    ) -> None:
        """Build and validate a visualizer from a raw execution history.

        Args:
            history: A sequence of history entries, in execution order (see
                the module-level "Duck typing" section for the accepted
                shapes). May be empty only if ``allow_empty=True``.
            num_qubits: Number of qubits the history was recorded on. If
                omitted, it is inferred from the first step's state vector;
                required (and must be explicit) when ``history`` is empty.
            initial_state: The state before the first step was applied
                (typically the ``|00...0>`` ground state). If omitted, the
                ground state for ``num_qubits`` is used.
            precision: Default number of decimal places used when rounding
                values for display. Must be a non-negative integer.
            allow_empty: If ``True``, an empty ``history`` is accepted
                (useful for a circuit that has been loaded but not yet run).
                If ``False`` (the default), an empty history raises
                :class:`EmptyHistoryError`.

        Raises:
            EmptyHistoryError: If ``history`` is ``None`` or empty and
                ``allow_empty`` is ``False``.
            ValueError: If ``precision`` is negative, or if ``history`` is
                empty, ``allow_empty`` is ``True``, and ``num_qubits`` was
                not supplied.
            InvalidHistoryEntryError: If any entry is ``None`` or of an
                unsupported type.
            InvalidGateError: If any entry is missing a gate name.
            InvalidQubitError: If any entry is missing target qubits, or
                has non-integer/negative/overlapping qubit indices.
            InvalidStateVectorError: If any entry's state vector is
                missing, malformed, or invalid.
            InvalidProbabilityError: If any entry supplies explicit
                probabilities that are invalid.
            StepOrderError: If step numbers are not strictly increasing.
        """
        if precision < 0:
            raise ValueError(f"precision must be >= 0, got {precision}.")
        self.precision: int = precision

        self._steps: Tuple[StepRecord, ...] = self._build_steps(history, allow_empty=allow_empty)

        if self._steps:
            inferred_num_qubits = self._steps[0].statevector.num_qubits
        else:
            inferred_num_qubits = None

        if num_qubits is None:
            if inferred_num_qubits is None:
                raise ValueError(
                    "num_qubits must be supplied explicitly for an empty history."
                )
            num_qubits = inferred_num_qubits
        elif inferred_num_qubits is not None and num_qubits != inferred_num_qubits:
            raise InvalidStateVectorError(
                f"num_qubits={num_qubits} does not match the "
                f"{inferred_num_qubits}-qubit state vectors found in history."
            )
        self._num_qubits: int = num_qubits

        if initial_state is not None:
            if initial_state.num_qubits != self._num_qubits:
                raise InvalidStateVectorError(
                    f"initial_state has {initial_state.num_qubits} qubit(s), "
                    f"expected {self._num_qubits}."
                )
            self._initial_state: StateVector = initial_state.copy()
        else:
            self._initial_state = StateVector(self._num_qubits)

        self._index_by_step: Dict[int, int] = {
            record.step: position for position, record in enumerate(self._steps)
        }

        # Lazy, per-step caches -- populated on first request only, so
        # building a visualizer over a long history stays cheap until a
        # particular derived view is actually needed.
        self._probability_cache: Dict[int, Dict[str, float]] = {}
        self._state_plot_cache: Dict[int, StateVectorPlot] = {}
        self._histogram_cache: Dict[int, Histogram] = {}
        self._bloch_cache: Dict[Tuple[int, int], Dict[str, float]] = {}
        self._amplitude_change_cache: Dict[int, Tuple[AmplitudeChange, ...]] = {}

        logger.debug(
            "StepVisualizer built with %d step(s) over %d qubit(s).",
            len(self._steps),
            self._num_qubits,
        )

    # ---------------------------------------------------------------- #
    # Alternative constructors
    # ---------------------------------------------------------------- #
    @classmethod
    def from_simulator(
        cls, simulator: object, *, precision: int = DEFAULT_PRECISION
    ) -> "StepVisualizer":
        """Build a visualizer directly from a live simulator-like object.

        Accepts anything exposing ``.history()`` (and, ideally,
        ``.num_qubits``) via duck typing -- in particular a
        ``simulator.simulator.QuantumSimulator`` -- without hard-importing
        that class, avoiding a circular dependency.

        Args:
            simulator: An object with a ``history()`` method returning the
                same shape as ``QuantumSimulator.history()``.
            precision: Default number of decimal places used when rounding
                values for display.

        Returns:
            A :class:`StepVisualizer` over the simulator's current history.
            An empty history is accepted (``allow_empty=True``), matching a
            circuit that has been loaded but not yet run.

        Raises:
            InvalidHistoryEntryError: If ``simulator`` does not expose a
                callable ``history()`` method.
        """
        history_method = getattr(simulator, "history", None)
        if not callable(history_method):
            raise InvalidHistoryEntryError(
                f"{simulator!r} does not expose a callable 'history()' method."
            )
        num_qubits = getattr(simulator, "num_qubits", None)
        return cls(
            history_method(),
            num_qubits=num_qubits,
            precision=precision,
            allow_empty=True,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, precision: int = DEFAULT_PRECISION) -> "StepVisualizer":
        """Reconstruct a visualizer from data previously produced by :meth:`to_dict`.

        Args:
            data: A mapping with (at minimum) a ``"timeline"`` key -- a
                list of per-step dictionaries shaped like
                :meth:`StepRecord.to_dict`'s output -- and, optionally, a
                ``"num_qubits"`` key.
            precision: Default number of decimal places used when rounding
                values for display.

        Returns:
            The reconstructed :class:`StepVisualizer`.

        Raises:
            InvalidHistoryEntryError: If ``data`` is ``None`` or is not a
                mapping, or is missing the ``"timeline"`` key.
        """
        if not isinstance(data, Mapping):
            raise InvalidHistoryEntryError(
                f"from_dict expects a mapping, got {type(data).__name__}."
            )
        if "timeline" not in data:
            raise InvalidHistoryEntryError("from_dict payload is missing a 'timeline' key.")

        num_qubits = data.get("num_qubits")
        return cls(
            data["timeline"],
            num_qubits=num_qubits,
            precision=precision,
            allow_empty=True,
        )

    # ---------------------------------------------------------------- #
    # Basic properties
    # ---------------------------------------------------------------- #
    @property
    def num_qubits(self) -> int:
        """int: Size of the qubit register this history was recorded on."""
        return self._num_qubits

    @property
    def total_steps(self) -> int:
        """int: Total number of executed steps in this history."""
        return len(self._steps)

    @property
    def steps(self) -> Tuple[StepRecord, ...]:
        """Tuple[StepRecord, ...]: All steps, in execution order."""
        return self._steps

    # ---------------------------------------------------------------- #
    # Analysis helpers
    # ---------------------------------------------------------------- #
    def initial_state(self) -> StateVector:
        """Return the state before the first step was applied.

        Returns:
            An independent copy of the initial :class:`StateVector`
            (the ``|00...0>`` ground state, unless an explicit
            ``initial_state`` was supplied at construction time).
        """
        return self._initial_state.copy()

    def final_state(self) -> StateVector:
        """Return the state after the last step was applied.

        Returns:
            An independent copy of the final :class:`StateVector`. Equal to
            :meth:`initial_state` if this history has no steps.
        """
        if not self._steps:
            return self._initial_state.copy()
        return self._steps[-1].statevector.copy()

    def step_at(self, step_number: int) -> StepRecord:
        """Look up a single step by its 1-based step number.

        Args:
            step_number: The step number to retrieve.

        Returns:
            The matching :class:`StepRecord`.

        Raises:
            StepNotFoundError: If no step with ``step_number`` exists.
        """
        position = self._index_by_step.get(step_number)
        if position is None:
            valid = sorted(self._index_by_step)
            raise StepNotFoundError(
                f"No step numbered {step_number!r} in this history "
                f"(valid step numbers: {valid})."
            )
        return self._steps[position]

    def gate_usage_summary(self) -> GateUsageSummary:
        """Summarize which gates were used, and how often, across the history.

        Returns:
            A :class:`GateUsageSummary`.
        """
        return GateUsageSummary.from_steps(self._steps)

    def execution_summary(self) -> ExecutionSummary:
        """Summarize the entire execution history in one structure.

        Returns:
            An :class:`ExecutionSummary` covering qubit count, step count,
            qubits touched, gate usage, and (if present) timing data.
        """
        qubits_touched = sorted({qubit for step in self._steps for qubit in step.qubits})
        durations = [step.duration_seconds for step in self._steps]
        has_durations = bool(self._steps) and all(d is not None for d in durations)
        total_duration = sum(durations) if has_durations else None  # type: ignore[arg-type]
        has_timestamps = bool(self._steps) and all(
            step.timestamp is not None for step in self._steps
        )
        return ExecutionSummary(
            num_qubits=self._num_qubits,
            total_steps=self.total_steps,
            qubits_touched=tuple(qubits_touched),
            gate_usage=self.gate_usage_summary(),
            total_duration_seconds=total_duration,
            has_timestamps=has_timestamps,
            has_durations=has_durations,
        )

    def amplitude_changes(
        self,
        step_number: int,
        *,
        tolerance: float = CHANGE_TOLERANCE,
        precision: Optional[int] = None,
    ) -> Tuple[AmplitudeChange, ...]:
        """Return basis states whose probability changed at a given step.

        Compares ``step_number``'s state against the immediately preceding
        one (the initial ground state, if ``step_number`` is the first
        step in the history).

        Args:
            step_number: The step to compute changes *for* (i.e. the
                "after" state; the "before" state is the previous step).
            tolerance: Minimum absolute probability delta required for a
                basis state to be reported as "changed".
            precision: If given, round the reported probabilities/deltas to
                this many decimal places.

        Returns:
            A tuple of :class:`AmplitudeChange`, one per basis state whose
            probability moved by more than ``tolerance``, ordered by basis
            index. Cached per ``(step_number)`` for ``tolerance=
            CHANGE_TOLERANCE`` (the common case); other tolerances are
            always recomputed.

        Raises:
            StepNotFoundError: If ``step_number`` does not exist.
        """
        use_cache = tolerance == self.CHANGE_TOLERANCE and precision is None
        if use_cache and step_number in self._amplitude_change_cache:
            return self._amplitude_change_cache[step_number]

        after_record = self.step_at(step_number)  # validates step_number
        position = self._index_by_step[step_number]
        before_state = self._initial_state if position == 0 else self._steps[position - 1].statevector

        before_probs = before_state.probabilities()
        after_probs = after_record.statevector.probabilities()

        changes = []
        for index, (before_p, after_p) in enumerate(zip(before_probs, after_probs)):
            delta = float(after_p) - float(before_p)
            if abs(delta) <= tolerance:
                continue
            label = basis_label(index, self._num_qubits)
            before_p, after_p, delta = float(before_p), float(after_p), float(delta)
            if precision is not None:
                before_p, after_p, delta = (
                    round(before_p, precision),
                    round(after_p, precision),
                    round(delta, precision),
                )
            changes.append(
                AmplitudeChange(
                    index=index,
                    label=f"|{label}>",
                    before_probability=before_p,
                    after_probability=after_p,
                    delta_probability=delta,
                )
            )

        result = tuple(changes)
        if use_cache:
            self._amplitude_change_cache[step_number] = result
        return result

    # ---------------------------------------------------------------- #
    # Per-step derived views (lazy + cached)
    # ---------------------------------------------------------------- #
    def step_probabilities(
        self, step_number: int, *, precision: Optional[int] = None
    ) -> Dict[str, float]:
        """Return the (cached) probability distribution at a given step.

        Args:
            step_number: The step to compute probabilities for.
            precision: If given, round each probability to this many
                decimal places (bypasses the cache, since the cache always
                stores full-precision values).

        Returns:
            An ordered mapping from ket labels to probabilities.

        Raises:
            StepNotFoundError: If ``step_number`` does not exist.
        """
        record = self.step_at(step_number)
        if precision is not None:
            return record.probabilities(precision=precision)
        if step_number not in self._probability_cache:
            self._probability_cache[step_number] = record.probabilities()
        return dict(self._probability_cache[step_number])

    def step_histogram(
        self, step_number: int, *, precision: Optional[int] = None
    ) -> Histogram:
        """Return a (cached) :class:`~simulator.histogram.Histogram` for a step.

        Args:
            step_number: The step to build a histogram for.
            precision: Display precision passed through to
                :meth:`Histogram.from_probability_dict`.

        Returns:
            A :class:`~simulator.histogram.Histogram` of that step's state.

        Raises:
            StepNotFoundError: If ``step_number`` does not exist.
        """
        effective_precision = self.precision if precision is None else precision
        cache_key = step_number if precision is None else None
        if cache_key is not None and cache_key in self._histogram_cache:
            return self._histogram_cache[cache_key]

        histogram = Histogram.from_probability_dict(
            self.step_probabilities(step_number), precision=effective_precision
        )
        if cache_key is not None:
            self._histogram_cache[cache_key] = histogram
        return histogram

    def step_state_plot(
        self, step_number: int, *, precision: Optional[int] = None
    ) -> StateVectorPlot:
        """Return a (cached) :class:`~simulator.statevectorplot.StateVectorPlot` for a step.

        Args:
            step_number: The step to build a plot for.
            precision: Display precision passed through to
                :meth:`StateVectorPlot.from_statevector`.

        Returns:
            A :class:`~simulator.statevectorplot.StateVectorPlot` of that
            step's state.

        Raises:
            StepNotFoundError: If ``step_number`` does not exist.
        """
        effective_precision = self.precision if precision is None else precision
        cache_key = step_number if precision is None else None
        if cache_key is not None and cache_key in self._state_plot_cache:
            return self._state_plot_cache[cache_key]

        record = self.step_at(step_number)
        plot = StateVectorPlot.from_statevector(record.statevector, precision=effective_precision)
        if cache_key is not None:
            self._state_plot_cache[cache_key] = plot
        return plot

    def step_bloch_data(self, step_number: int, qubit: int) -> Dict[str, float]:
        """Return (cached) single-qubit Bloch-sphere coordinates for a step.

        Args:
            step_number: The step to compute Bloch coordinates for.
            qubit: Index of the qubit to project onto the Bloch sphere.

        Returns:
            A dictionary with keys ``"x"``, ``"y"``, and ``"z"``.

        Raises:
            StepNotFoundError: If ``step_number`` does not exist.
            InvalidQubitError: If ``qubit`` is out of range.
        """
        record = self.step_at(step_number)
        if not 0 <= qubit < self._num_qubits:
            raise InvalidQubitError(
                f"Step {step_number}: qubit {qubit} out of range for a "
                f"{self._num_qubits}-qubit register."
            )

        cache_key = (step_number, qubit)
        if cache_key in self._bloch_cache:
            return dict(self._bloch_cache[cache_key])

        rho = record.statevector.reduced_density_matrix(qubit)
        bloch = {
            "x": float(2.0 * rho[0, 1].real),
            "y": float(2.0 * rho[0, 1].imag),
            "z": float((rho[0, 0] - rho[1, 1]).real),
        }
        self._bloch_cache[cache_key] = bloch
        return dict(bloch)

    # ---------------------------------------------------------------- #
    # Timeline & export
    # ---------------------------------------------------------------- #
    def timeline(
        self,
        *,
        include_state_plot: bool = False,
        include_histogram: bool = False,
        include_bloch: bool = False,
        bloch_qubits: Optional[Sequence[int]] = None,
        precision: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Build the structured, ordered execution timeline.

        Args:
            include_state_plot: If ``True``, include each step's amplitude/
                phase data (via :meth:`step_state_plot`) under a
                ``"state_plot"`` key. Off by default, since it roughly
                doubles the payload size.
            include_histogram: If ``True``, include each step's probability
                histogram (via :meth:`step_histogram`) under a
                ``"histogram"`` key.
            include_bloch: If ``True``, include single-qubit Bloch
                coordinates under a ``"bloch"`` key (a mapping from qubit
                index to ``{"x", "y", "z"}``).
            bloch_qubits: Which qubits to compute Bloch data for when
                ``include_bloch`` is ``True``. Defaults to every qubit in
                the register.
            precision: If given, round probability/plot/histogram values to
                this many decimal places; otherwise :attr:`precision` (this
                visualizer's default) is used.

        Returns:
            A list of per-step dictionaries, one per :class:`StepRecord`,
            each containing at minimum ``step``, ``gate``, ``params``,
            ``targets``, ``controls``, ``statevector``, ``probabilities``,
            ``timestamp``, and ``duration_seconds``.
        """
        effective_precision = self.precision if precision is None else precision
        qubits_for_bloch = (
            range(self._num_qubits) if bloch_qubits is None else list(bloch_qubits)
        )

        entries = []
        for record in self._steps:
            entry = record.to_dict(precision=effective_precision)
            if include_state_plot:
                entry["state_plot"] = self.step_state_plot(
                    record.step, precision=effective_precision
                ).to_dict()
            if include_histogram:
                entry["histogram"] = self.step_histogram(
                    record.step, precision=effective_precision
                ).to_dict()
            if include_bloch:
                entry["bloch"] = {
                    qubit: self.step_bloch_data(record.step, qubit)
                    for qubit in qubits_for_bloch
                }
            entries.append(entry)

        logger.debug("Timeline generated for %d step(s).", len(entries))
        return entries

    def to_dict(
        self,
        *,
        include_state_plot: bool = False,
        include_histogram: bool = False,
        include_bloch: bool = False,
        bloch_qubits: Optional[Sequence[int]] = None,
        precision: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Export this visualizer as a JSON-safe, frontend-friendly dictionary.

        The output uses only plain lists/dicts/floats/ints/strings (no
        backend-specific plotting objects), so it can be handed directly to
        Plotly, Chart.js, Three.js, or a React component.

        Args:
            include_state_plot: See :meth:`timeline`.
            include_histogram: See :meth:`timeline`.
            include_bloch: See :meth:`timeline`.
            bloch_qubits: See :meth:`timeline`.
            precision: See :meth:`timeline`.

        Returns:
            A dictionary with ``num_qubits``, ``total_steps``,
            ``initial_state``, ``final_state``, ``gate_usage_summary``,
            ``execution_summary``, and ``timeline`` keys.
        """
        effective_precision = self.precision if precision is None else precision
        payload = {
            "num_qubits": self._num_qubits,
            "total_steps": self.total_steps,
            "initial_state": self.initial_state().to_dict(),
            "final_state": self.final_state().to_dict(),
            "gate_usage_summary": self.gate_usage_summary().to_dict(),
            "execution_summary": self.execution_summary().to_dict(),
            "timeline": self.timeline(
                include_state_plot=include_state_plot,
                include_histogram=include_histogram,
                include_bloch=include_bloch,
                bloch_qubits=bloch_qubits,
                precision=effective_precision,
            ),
        }
        logger.debug("StepVisualizer exported to_dict (%d step(s)).", self.total_steps)
        return payload

    def to_json(
        self,
        *,
        include_state_plot: bool = False,
        include_histogram: bool = False,
        include_bloch: bool = False,
        bloch_qubits: Optional[Sequence[int]] = None,
        precision: Optional[int] = None,
        indent: Optional[int] = None,
    ) -> str:
        """Export this visualizer as a JSON string.

        Args:
            include_state_plot: See :meth:`timeline`.
            include_histogram: See :meth:`timeline`.
            include_bloch: See :meth:`timeline`.
            bloch_qubits: See :meth:`timeline`.
            precision: See :meth:`timeline`.
            indent: Optional indentation passed through to ``json.dumps``
                for pretty-printing.

        Returns:
            A JSON-encoded string equivalent to
            ``json.dumps(self.to_dict(...))``.
        """
        payload = self.to_dict(
            include_state_plot=include_state_plot,
            include_histogram=include_histogram,
            include_bloch=include_bloch,
            bloch_qubits=bloch_qubits,
            precision=precision,
        )
        logger.debug("StepVisualizer exported to_json (%d step(s)).", self.total_steps)
        return json.dumps(payload, indent=indent)

    # ---------------------------------------------------------------- #
    # Construction / validation helpers
    # ---------------------------------------------------------------- #
    def _build_steps(
        self, history: Optional[Sequence[object]], *, allow_empty: bool
    ) -> Tuple[StepRecord, ...]:
        """Validate and normalize a raw history into a tuple of :class:`StepRecord`.

        Args:
            history: The raw history to normalize (see the module-level
                "Duck typing" section).
            allow_empty: Whether an empty/``None`` history is acceptable.

        Returns:
            The normalized, validated steps, in their original order.

        Raises:
            EmptyHistoryError: If ``history`` is ``None`` or empty and
                ``allow_empty`` is ``False``.
            StepOrderError: If step numbers are not strictly increasing.
            (Plus every exception documented on :meth:`_normalize_entry`.)
        """
        if history is None or len(history) == 0:
            if allow_empty:
                return ()
            raise EmptyHistoryError(
                "Execution history is empty. Pass allow_empty=True if an "
                "empty history is expected (e.g. before a circuit has run)."
            )

        records = [self._normalize_entry(index, entry) for index, entry in enumerate(history)]

        previous_step: Optional[int] = None
        for record in records:
            if previous_step is not None and record.step <= previous_step:
                raise StepOrderError(
                    f"History is not in strictly increasing step order: "
                    f"step {record.step} follows step {previous_step}."
                )
            previous_step = record.step

        return tuple(records)

    def _normalize_entry(self, position: int, raw_entry: object) -> StepRecord:
        """Normalize a single raw history entry into a :class:`StepRecord`.

        Args:
            position: 0-based position of ``raw_entry`` within the raw
                history, used to derive a default step number and for
                error messages before a step number is known.
            raw_entry: The raw entry (mapping or attribute-bearing object).

        Returns:
            The normalized :class:`StepRecord`.

        Raises:
            InvalidHistoryEntryError: If ``raw_entry`` is ``None`` or of an
                unsupported type.
            InvalidGateError: If the gate name is missing or empty.
            InvalidQubitError: If target qubits are missing, invalid, or
                overlap with control qubits.
            InvalidStateVectorError: If the state vector is missing,
                malformed, or invalid.
            InvalidProbabilityError: If explicit probabilities are supplied
                and are invalid.
        """
        if raw_entry is None:
            raise InvalidHistoryEntryError(
                f"History entry at position {position} is None."
            )
        is_mapping = isinstance(raw_entry, Mapping)
        has_expected_shape = is_mapping or any(
            hasattr(raw_entry, name) for name in ("step", "gate", "statevector", "targets")
        )
        if not has_expected_shape:
            # Rejects primitives (e.g. a bare int or string) that could
            # never carry the fields a history entry needs.
            raise InvalidHistoryEntryError(
                f"History entry at position {position} is of unsupported "
                f"type {type(raw_entry).__name__}; expected a mapping or "
                f"an object exposing 'step'/'gate'/'statevector'/'targets'."
            )

        step_number = _get_field(raw_entry, "step", "step_number", default=position + 1)
        if not isinstance(step_number, (int, np.integer)) or isinstance(step_number, bool):
            raise InvalidHistoryEntryError(
                f"History entry at position {position}: 'step' must be an "
                f"integer, got {step_number!r} ({type(step_number).__name__})."
            )
        step_number = int(step_number)

        gate = _get_field(raw_entry, "gate", "gate_name", "symbol", default=None)
        if not isinstance(gate, str) or not gate.strip():
            raise InvalidGateError(
                f"Step {step_number}: missing or empty gate name (got {gate!r})."
            )

        raw_targets = _get_field(raw_entry, "targets", "target_qubits", default=None)
        if raw_targets is None:
            raise InvalidQubitError(
                f"Step {step_number} (gate {gate!r}): missing target qubit information."
            )
        targets = _coerce_qubit_tuple(raw_targets, field_name="targets", step_number=step_number)
        if not targets:
            raise InvalidQubitError(
                f"Step {step_number} (gate {gate!r}): 'targets' must contain "
                f"at least one qubit index."
            )

        raw_controls = _get_field(raw_entry, "controls", "control_qubits", default=())
        controls = _coerce_qubit_tuple(raw_controls, field_name="controls", step_number=step_number)

        overlap = set(targets) & set(controls)
        if overlap:
            raise InvalidQubitError(
                f"Step {step_number} (gate {gate!r}): qubit(s) {sorted(overlap)} "
                f"appear in both 'targets' and 'controls'."
            )

        raw_statevector = _get_field(raw_entry, "statevector", "state_vector", "state", default=None)
        statevector = self._coerce_state_vector(raw_statevector, gate=gate, step_number=step_number)

        raw_probabilities = _get_field(raw_entry, "probabilities", default=None)
        if raw_probabilities is not None:
            self._validate_explicit_probabilities(
                raw_probabilities, gate=gate, step_number=step_number
            )

        params = _get_field(raw_entry, "params", "parameters", default=None)
        if params is None:
            theta = _get_field(raw_entry, "theta", default=None)
            params = {"theta": theta} if theta is not None else {}
        elif not isinstance(params, Mapping):
            raise InvalidHistoryEntryError(
                f"Step {step_number} (gate {gate!r}): 'params' must be a "
                f"mapping, got {type(params).__name__}."
            )

        timestamp = _get_field(raw_entry, "timestamp", default=None)
        if timestamp is not None and not isinstance(timestamp, Real):
            raise InvalidHistoryEntryError(
                f"Step {step_number} (gate {gate!r}): 'timestamp' must be "
                f"numeric, got {type(timestamp).__name__}."
            )

        duration = _get_field(raw_entry, "duration_seconds", "duration", default=None)
        if duration is not None:
            if not isinstance(duration, Real):
                raise InvalidHistoryEntryError(
                    f"Step {step_number} (gate {gate!r}): 'duration_seconds' "
                    f"must be numeric, got {type(duration).__name__}."
                )
            if duration < 0:
                raise InvalidHistoryEntryError(
                    f"Step {step_number} (gate {gate!r}): 'duration_seconds' "
                    f"must be non-negative, got {duration!r}."
                )

        return StepRecord(
            step=step_number,
            gate=gate,
            targets=targets,
            controls=controls,
            statevector=statevector,
            params=dict(params),
            timestamp=float(timestamp) if timestamp is not None else None,
            duration_seconds=float(duration) if duration is not None else None,
        )

    @staticmethod
    def _coerce_state_vector(
        raw_statevector: object, *, gate: str, step_number: int
    ) -> StateVector:
        """Coerce a raw state-vector field into a validated :class:`StateVector`.

        Accepts a :class:`StateVector` directly, a serialized dict (as
        produced by ``StateVector.to_dict()``), or a raw sequence of
        complex amplitudes.

        Args:
            raw_statevector: The raw value to coerce.
            gate: Gate name of the owning step, used only for error
                messages.
            step_number: Step number of the owning step, used only for
                error messages.

        Returns:
            A validated :class:`StateVector`.

        Raises:
            InvalidStateVectorError: If ``raw_statevector`` is ``None``, of
                an unsupported type, has a non-power-of-two length, or
                contains non-finite (NaN/Infinity) or all-zero amplitudes.
        """
        if raw_statevector is None:
            raise InvalidStateVectorError(
                f"Step {step_number} (gate {gate!r}): missing state vector."
            )

        try:
            if isinstance(raw_statevector, StateVector):
                statevector = raw_statevector
            elif isinstance(raw_statevector, Mapping):
                statevector = StateVector.from_dict(raw_statevector)
            else:
                amplitudes = np.asarray(list(raw_statevector), dtype=complex)
                if amplitudes.size == 0:
                    raise ValueError("amplitude sequence is empty.")
                if np.any(np.isnan(amplitudes)) or np.any(np.isinf(amplitudes)):
                    raise ValueError("amplitude sequence contains NaN/Infinity values.")
                if np.isclose(np.linalg.norm(amplitudes), 0.0):
                    raise ValueError("amplitude sequence is all-zero (non-normalizable).")
                statevector = StateVector.from_amplitudes(amplitudes)
        except (ValueError, TypeError, KeyError) as exc:
            raise InvalidStateVectorError(
                f"Step {step_number} (gate {gate!r}): invalid state vector "
                f"({exc})."
            ) from exc

        return statevector

    @staticmethod
    def _validate_explicit_probabilities(
        raw_probabilities: object, *, gate: str, step_number: int
    ) -> None:
        """Validate an explicitly supplied probability distribution.

        This only validates probabilities the caller supplied directly on
        a history entry (an optional override); probabilities computed
        from a step's state vector are always valid by construction.

        Args:
            raw_probabilities: The raw probabilities to validate (mapping
                of label to probability, or a plain sequence of values).
            gate: Gate name of the owning step, used only for error
                messages.
            step_number: Step number of the owning step, used only for
                error messages.

        Raises:
            InvalidProbabilityError: If any value is missing, non-numeric,
                outside ``[0, 1]``, or the distribution does not sum to
                ``1`` within tolerance.
        """
        values = (
            list(raw_probabilities.values())
            if isinstance(raw_probabilities, Mapping)
            else list(raw_probabilities)
        )
        if not values:
            raise InvalidProbabilityError(
                f"Step {step_number} (gate {gate!r}): 'probabilities' must "
                f"not be empty."
            )
        for value in values:
            if not isinstance(value, Real) or isinstance(value, bool):
                raise InvalidProbabilityError(
                    f"Step {step_number} (gate {gate!r}): probability values "
                    f"must be numeric, got {value!r} ({type(value).__name__})."
                )
            if not 0.0 <= float(value) <= 1.0 + 1e-9:
                raise InvalidProbabilityError(
                    f"Step {step_number} (gate {gate!r}): probability "
                    f"{value!r} is outside the valid range [0, 1]."
                )
        total = float(sum(values))
        if not np.isclose(total, 1.0, atol=1e-6):
            raise InvalidProbabilityError(
                f"Step {step_number} (gate {gate!r}): probabilities must sum "
                f"to 1, got {total}."
            )

    # ---------------------------------------------------------------- #
    # Dunder methods
    # ---------------------------------------------------------------- #
    def __len__(self) -> int:
        """Return the total number of steps."""
        return len(self._steps)

    def __iter__(self):
        """Iterate over steps, in execution order."""
        return iter(self._steps)

    def __getitem__(self, step_number: int) -> StepRecord:
        """Alias for :meth:`step_at`, enabling ``visualizer[step_number]``."""
        return self.step_at(step_number)

    def __repr__(self) -> str:
        return f"StepVisualizer(num_qubits={self._num_qubits}, total_steps={self.total_steps})"
