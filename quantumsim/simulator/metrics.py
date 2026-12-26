"""metrics.py

Metrics, analytics, and reporting layer for QuantumSim.

Purpose
-------
This module is QuantumSim's single, centralized place for turning
*already-computed* circuit descriptions, execution results, state
vectors, and probability distributions into structured, JSON-safe
metrics that a UI, notebook, report, or CI check can consume.

It performs **no quantum simulation**: it never applies a gate, never
evolves a state, and never mutates any circuit, state vector, or
probability array handed to it. Every function here is a pure,
read-only function of its inputs (see "Immutability and Safety"
below) -- exactly like ``histogram.py`` and ``statevectorplot.py``,
whose "measure/analyze, never build" philosophy this module follows
and extends to the circuit- and execution-level.

Decoupling
----------
``metrics.py`` intentionally does **not** hard-import
``simulator.py``, ``circuit.py``, ``gate_engine.py``, or
``statevector.py``. Instead, every function that consumes a
"circuit-like" or "simulator-like" object uses duck typing (mirroring
the defensive-import / attribute-or-mapping extraction pattern already
used throughout the project, e.g. ``simulator.py``'s ``_get_attr`` and
``circuit.py``'s ``CircuitOperation``). This keeps ``metrics.py`` a
leaf module that can be imported by (or added to) any layer of
QuantumSim without introducing a circular dependency, and lets it
analyze circuits/results built by other tools that merely *resemble*
QuantumSim's own shapes.

Accepted "circuit-like" shapes (see :func:`_extract_operations`):
    * An object exposing ``.num_qubits`` and ``.operations`` (matching
      ``simulator.circuit.Circuit`` exactly).
    * A plain ``list``/``tuple`` of raw operations (an explicit
      ``num_qubits`` argument is then required).

Accepted "operation-like" shapes, per entry (see
:func:`_operation_info`):
    * An object with ``.gate_name``/``.gate`` and ``.targets``
      (optionally ``.controls``/``.theta``) -- matches
      ``simulator.circuit.CircuitOperation`` and
      ``simulator.simulator.NormalizedOperation`` exactly.
    * A mapping with the equivalent keys.
    * A ``(gate, targets)``, ``(gate, targets, controls)``, or
      ``(gate, targets, controls, theta)`` tuple/list.

What this module does NOT do
-----------------------------
* It does not build, validate, or execute circuits (see
  ``circuit.py`` / ``validator.py`` / ``gate_engine.py`` / ``simulator.py``).
* It does not decide whether a circuit *should* run; it only reports
  on data already produced.
* It is not a scientifically standardized quantum-complexity library --
  :func:`compute_complexity_score` is explicitly a project-defined,
  documented heuristic (see its docstring), not a peer-reviewed metric.

Typical usage example::

    from simulator.circuit import Circuit
    from metrics import (
        compute_circuit_metrics,
        compute_execution_metrics,
        compute_state_metrics,
        compute_complexity_score,
        MetricAnalyzer,
    )

    circuit = Circuit(2)
    circuit.h(0)
    circuit.cnot(0, 1)

    circuit_metrics = compute_circuit_metrics(circuit)
    complexity = compute_complexity_score(circuit_metrics)

    analyzer = MetricAnalyzer(
        circuit_metrics=circuit_metrics,
        complexity_score=complexity,
    )
    print(analyzer.to_json())

Dependencies
------------
* ``numpy`` -- vectorized statistics over state vectors / probability
  arrays.
* Python standard library only, otherwise (``json``, ``logging``,
  ``dataclasses``, ``math``, ``statistics``).
* ``plotly`` -- **optional**, imported lazily only inside the
  ``plot_*`` helpers at the bottom of this module. The rest of the
  module works with no Plotly installation present.
"""

from __future__ import annotations

import json
import logging
import math
import statistics as pystats
from collections import Counter
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from numbers import Real
from typing import (
    Any,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    Union,
    runtime_checkable,
)

import numpy as np

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


# ==========================================================================
# Module constants
# ==========================================================================
#: Schema version written by every ``to_dict``/``to_json`` method in this
#: module. Bump this if the on-disk/wire dict shape ever changes in a way
#: downstream tooling needs to branch on; ``from_dict``/``from_json``
#: currently accept and ignore it, so old payloads still load.
SCHEMA_VERSION: int = 1

#: Centralized absolute tolerance used for every floating-point
#: comparison in this module (normalization checks, "is this
#: probability effectively zero", etc.), unless a call overrides it.
DEFAULT_TOLERANCE: float = 1e-9

#: QuantumSim's simulator currently supports at most this many qubits
#: (dense-statevector representation); used only for sanity-checking
#: metrics inputs, never enforced as a hard limit by this module itself.
MAX_SUPPORTED_QUBITS: int = 4

#: Default weights used by :func:`compute_complexity_score`. See that
#: function's docstring for the formula and an explanation of each term.
DEFAULT_COMPLEXITY_WEIGHTS: Dict[str, float] = {
    "gate_count": 1.0,
    "circuit_depth": 2.0,
    "multi_qubit_gates": 3.0,
    "parameterized_gates": 1.5,
    "num_qubits": 1.0,
}


# ==========================================================================
# Custom exceptions
# ==========================================================================
class MetricsError(Exception):
    """Base class for every exception raised by :mod:`metrics`.

    Catching just this one type is sufficient to cover every failure
    mode of metric computation, validation, or serialization in this
    module.
    """


class InvalidMetricsInputError(MetricsError):
    """Raised when the *input* to a metrics function is invalid.

    Covers ``None`` inputs, empty circuits/probability arrays, malformed
    operation shapes, out-of-range qubit indices, NaN/Infinity values,
    and negative probabilities.
    """


class MetricsCalculationError(MetricsError):
    """Raised when a metric cannot be computed despite superficially
    valid input -- e.g. an internal numerical inconsistency that a
    :class:`InvalidMetricsInputError` would not accurately describe.
    """


# ==========================================================================
# Structural (duck-typing) protocols -- documentation only, not enforced
# ==========================================================================
@runtime_checkable
class CircuitLike(Protocol):
    """Structural shape accepted by :func:`compute_circuit_metrics`.

    Any object exposing ``num_qubits`` and an iterable ``operations``
    satisfies this protocol -- in particular
    ``simulator.circuit.Circuit`` -- without ``metrics.py`` needing to
    import that class.
    """

    num_qubits: int
    operations: Iterable[Any]


@runtime_checkable
class OperationLike(Protocol):
    """Structural shape accepted for a single circuit operation.

    Matches ``simulator.circuit.CircuitOperation`` and
    ``simulator.simulator.NormalizedOperation`` without importing
    either.
    """

    targets: Sequence[int]


# ==========================================================================
# Dataclasses -- metrics results
# ==========================================================================
@dataclass(frozen=True)
class CircuitMetrics:
    """Structural, static metrics describing a quantum circuit.

    Attributes:
        num_qubits: Size of the circuit's qubit register.
        gate_count: Total number of gate applications (operations).
        circuit_depth: Number of layers required to schedule every
            operation, packing operations on disjoint qubits into the
            same layer (see :func:`_compute_depth`).
        single_qubit_gates: Number of operations acting on exactly one
            qubit (no controls, one target).
        multi_qubit_gates: Number of operations acting on two or more
            qubits (controlled gates, SWAP, CCX, CSWAP, ...).
        parameterized_gates: Number of operations that carry a
            rotation/phase angle (``theta is not None``).
        unique_gate_types: Number of distinct gate names/symbols used.
        active_qubits: Number of qubits referenced by at least one
            operation.
        unused_qubits: Number of qubits never referenced by any
            operation (``num_qubits - active_qubits``).
        utilization_percentage: ``100 * active_qubits / num_qubits``.
        gate_counts: Mapping of gate name/symbol to occurrence count.
    """

    num_qubits: int
    gate_count: int
    circuit_depth: int
    single_qubit_gates: int
    multi_qubit_gates: int
    parameterized_gates: int
    unique_gate_types: int
    active_qubits: int
    unused_qubits: int
    utilization_percentage: float
    gate_counts: Dict[str, int] = field(default_factory=dict)
    active_qubit_indices: List[int] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize this metrics object into a JSON-safe dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class ExecutionMetrics:
    """Metrics describing a single simulation execution run.

    Attributes:
        execution_time: Wall-clock time, in seconds, spent executing.
        gates_executed: Number of gate operations actually applied.
        steps_executed: Number of discrete steps executed (may equal
            ``gates_executed`` for a one-gate-per-step simulator, or
            differ for a batching engine).
        gates_per_second: ``gates_executed / execution_time``, or
            ``0.0`` when ``execution_time`` is zero (never divides by
            zero).
        peak_memory: Approximate peak memory usage in bytes, if the
            caller supplied it; ``None`` when unavailable.
        average_time_per_gate: ``execution_time / gates_executed``, or
            ``0.0`` when ``gates_executed`` is zero.
        average_time_per_step: ``execution_time / steps_executed``, or
            ``0.0`` when ``steps_executed`` is zero.
        success: Whether the run completed without error.
    """

    execution_time: float
    gates_executed: int
    steps_executed: int
    gates_per_second: float
    peak_memory: Optional[int]
    average_time_per_gate: float
    average_time_per_step: float
    success: bool

    def to_dict(self) -> Dict[str, Any]:
        """Serialize this metrics object into a JSON-safe dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class StateMetrics:
    """Metrics describing a single quantum state vector.

    Attributes:
        state_dimension: Hilbert-space dimension (``2 ** num_qubits``).
        num_qubits: Number of qubits represented by the state.
        norm: Euclidean norm of the raw amplitude vector (``1.0`` for a
            properly normalized state; reported as-is otherwise).
        purity: Squared length of the state's Bloch/density-matrix
            representation. Always ``1.0`` for a state expressed as a
            statevector (QuantumSim's dense representation only ever
            stores pure states) -- retained as an explicit field for
            interface symmetry with any future density-matrix-based
            metric and as a numerical sanity check.
        entropy: Shannon entropy (base 2, in bits) of the state's
            measurement probability distribution.
        nonzero_amplitudes: Number of basis states whose probability
            exceeds the tolerance used when this object was built.
        max_probability: Highest single-basis-state probability.
        min_probability: Lowest *nonzero* single-basis-state
            probability (``0.0`` if every amplitude is negligible).
        most_probable_state: Ket label (e.g. ``"|01>"``) of the most
            probable basis state.
    """

    state_dimension: int
    num_qubits: int
    norm: float
    purity: float
    entropy: float
    nonzero_amplitudes: int
    max_probability: float
    min_probability: float
    most_probable_state: str

    def to_dict(self) -> Dict[str, Any]:
        """Serialize this metrics object into a JSON-safe dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class ProbabilityMetrics:
    """Metrics describing a discrete probability distribution.

    Attributes:
        number_of_states: Total number of outcomes in the distribution.
        nonzero_states: Number of outcomes with non-negligible
            probability.
        entropy: Shannon entropy (base 2, in bits).
        max_probability: Highest probability in the distribution.
        min_probability: Lowest *nonzero* probability in the
            distribution (``0.0`` if every value is negligible).
        average_probability: Arithmetic mean probability.
        std_probability: Population standard deviation (``ddof=0``) of
            the probabilities.
        normalization_error: ``abs(sum(probabilities) - 1.0)``.
        most_probable_state: Label of the single most probable
            outcome.
    """

    number_of_states: int
    nonzero_states: int
    entropy: float
    max_probability: float
    min_probability: float
    average_probability: float
    std_probability: float
    normalization_error: float
    most_probable_state: str

    def to_dict(self) -> Dict[str, Any]:
        """Serialize this metrics object into a JSON-safe dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class ComplexityScore:
    """A project-defined circuit complexity score.

    See :func:`compute_complexity_score` for the exact formula and an
    explicit disclaimer that this is **not** a scientifically
    standardized quantum-complexity measure.

    Attributes:
        total_score: The final, weighted-sum complexity score.
        breakdown: Per-term contribution to ``total_score``, keyed by
            the same names as ``weights``.
        weights: The weights actually used to compute this score
            (defaults merged with any caller overrides).
    """

    total_score: float
    breakdown: Dict[str, float]
    weights: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize this score into a JSON-safe dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class CircuitComparisonResult:
    """Result of comparing two circuits' :class:`CircuitMetrics`
    (typically an "original" circuit against an "optimized" one).

    Attributes:
        original_gate_count: Gate count of the original circuit.
        optimized_gate_count: Gate count of the optimized circuit.
        gates_removed: ``original_gate_count - optimized_gate_count``
            (negative if the optimized circuit has *more* gates).
        gate_reduction_percentage: ``100 * gates_removed /
            original_gate_count``, or ``0.0`` if the original circuit
            had zero gates.
        original_depth: Circuit depth of the original circuit.
        optimized_depth: Circuit depth of the optimized circuit.
        depth_reduction: ``original_depth - optimized_depth``.
        depth_reduction_percentage: ``100 * depth_reduction /
            original_depth``, or ``0.0`` if the original depth was zero.
        qubit_usage_change: ``optimized.active_qubits -
            original.active_qubits`` (positive means the optimized
            circuit uses *more* qubits).
    """

    original_gate_count: int
    optimized_gate_count: int
    gates_removed: int
    gate_reduction_percentage: float
    original_depth: int
    optimized_depth: int
    depth_reduction: int
    depth_reduction_percentage: float
    qubit_usage_change: int

    def to_dict(self) -> Dict[str, Any]:
        """Serialize this comparison into a JSON-safe dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class SimulationSnapshot:
    """A bundle of metrics captured from one simulation run.

    Used as the input to :func:`compare_simulations`. Every field is
    optional, so a snapshot can be built from whatever subset of
    metrics a caller happens to have computed.

    Attributes:
        circuit_metrics: Structural metrics of the circuit that was run.
        execution_metrics: Performance metrics of the run itself.
        state_metrics: Metrics of the resulting quantum state.
        probabilities: The resulting measurement probability
            distribution, keyed by ket label (e.g. ``"|01>"``).
    """

    circuit_metrics: Optional[CircuitMetrics] = None
    execution_metrics: Optional[ExecutionMetrics] = None
    state_metrics: Optional[StateMetrics] = None
    probabilities: Optional[Mapping[str, float]] = None


@dataclass(frozen=True)
class SimulationComparisonResult:
    """Result of comparing two :class:`SimulationSnapshot` instances.

    Every field is ``None`` when the corresponding data was not present
    on *both* snapshots being compared, so a caller can tell "not
    computed" apart from "computed and identical".

    Attributes:
        execution_time_delta: ``candidate - baseline`` execution time,
            in seconds.
        gate_count_delta: ``candidate - baseline`` gate count.
        circuit_depth_delta: ``candidate - baseline`` circuit depth.
        memory_delta: ``candidate - baseline`` peak memory, in bytes.
        statevector_norm_delta: ``candidate - baseline`` state-vector
            norm.
        probability_distributions_match: ``True`` if every shared
            outcome's probability matches within tolerance and no
            outcome exists in only one distribution with non-negligible
            probability.
        max_probability_difference: Largest absolute per-outcome
            probability difference found while comparing the two
            distributions.
    """

    execution_time_delta: Optional[float] = None
    gate_count_delta: Optional[int] = None
    circuit_depth_delta: Optional[int] = None
    memory_delta: Optional[int] = None
    statevector_norm_delta: Optional[float] = None
    probability_distributions_match: Optional[bool] = None
    max_probability_difference: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize this comparison into a JSON-safe dictionary."""
        return asdict(self)


# ==========================================================================
# Internal helpers -- numerical
# ==========================================================================
def _validate_positive_int(value: Any, name: str) -> int:
    """Validates that ``value`` is a non-negative-safe positive int.

    Args:
        value: The candidate value.
        name: Parameter name, used only for the error message.

    Returns:
        ``value`` as a plain ``int``.

    Raises:
        InvalidMetricsInputError: If ``value`` is not an ``int`` (bools
            rejected) or is not positive.
    """
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise InvalidMetricsInputError(
            f"{name} must be an int, got {type(value).__name__}."
        )
    if int(value) < 1:
        raise InvalidMetricsInputError(f"{name} must be a positive integer, got {value}.")
    return int(value)


def _validate_non_negative_real(value: Any, name: str) -> float:
    """Validates that ``value`` is a finite, non-negative real number.

    Args:
        value: The candidate value.
        name: Parameter name, used only for the error message.

    Returns:
        ``value`` as a plain ``float``.

    Raises:
        InvalidMetricsInputError: If ``value`` is ``None``, not a real
            number, NaN, infinite, or negative.
    """
    if value is None:
        raise InvalidMetricsInputError(f"{name} must not be None.")
    if isinstance(value, bool) or not isinstance(value, Real):
        raise InvalidMetricsInputError(
            f"{name} must be a real number, got {type(value).__name__}."
        )
    value = float(value)
    if math.isnan(value) or math.isinf(value):
        raise InvalidMetricsInputError(f"{name} must be finite, got {value!r}.")
    if value < 0:
        raise InvalidMetricsInputError(f"{name} must be non-negative, got {value!r}.")
    return value


def _safe_divide(numerator: float, denominator: float, *, default: float = 0.0) -> float:
    """Divides ``numerator`` by ``denominator``, never raising ``ZeroDivisionError``.

    Args:
        numerator: Dividend.
        denominator: Divisor.
        default: Value returned when ``denominator`` is (numerically)
            zero.

    Returns:
        ``numerator / denominator``, or ``default`` if ``denominator``
        is zero (within :data:`DEFAULT_TOLERANCE`).
    """
    if abs(denominator) <= DEFAULT_TOLERANCE:
        return default
    return numerator / denominator


def shannon_entropy(probabilities: Sequence[float], base: float = 2.0) -> float:
    """Computes the Shannon entropy of a probability distribution.

    ``H = -sum(p * log_base(p))``, ignoring (skipping) zero-probability
    outcomes safely -- ``0 * log(0)`` is mathematically ``0`` in the
    limit, so those terms are simply omitted rather than computed.

    Args:
        probabilities: A sequence of non-negative probabilities. Not
            required to sum to exactly ``1`` (callers that need a
            normalization check should use :func:`is_normalized_distribution`
            first).
        base: Logarithm base. Defaults to ``2`` (bits). Use ``math.e``
            for nats.

    Returns:
        The Shannon entropy, in the requested base. ``0.0`` for an
        empty input or an all-zero distribution.

    Raises:
        InvalidMetricsInputError: If any probability is negative, NaN,
            or infinite.

    Example:
        >>> shannon_entropy([1.0, 0.0])
        0.0
        >>> round(shannon_entropy([0.5, 0.5]), 6)
        1.0
    """
    array = np.asarray(probabilities, dtype=float)
    if array.size == 0:
        return 0.0
    if np.any(np.isnan(array)) or np.any(np.isinf(array)):
        raise InvalidMetricsInputError("probabilities must not contain NaN/Infinity.")
    if np.any(array < -DEFAULT_TOLERANCE):
        raise InvalidMetricsInputError("probabilities must not contain negative values.")

    nonzero = array[array > DEFAULT_TOLERANCE]
    if nonzero.size == 0:
        return 0.0
    result = float(-np.sum(nonzero * (np.log(nonzero) / np.log(base))))
    # Avoid returning a signed negative-zero (e.g. for a deterministic,
    # single-outcome distribution) purely due to floating-point sign
    # propagation through -1 * log(1) == -0.0.
    return result + 0.0


def is_normalized_distribution(
    probabilities: Sequence[float], *, tolerance: float = DEFAULT_TOLERANCE
) -> bool:
    """Checks whether a probability distribution sums to ``1`` within tolerance.

    Args:
        probabilities: A sequence of probabilities.
        tolerance: Absolute tolerance for the sum-to-one check.

    Returns:
        ``True`` if ``abs(sum(probabilities) - 1.0) <= tolerance``.
    """
    array = np.asarray(probabilities, dtype=float)
    return bool(np.isclose(np.sum(array), 1.0, atol=tolerance))


def _clamp_probabilities(array: np.ndarray, *, tolerance: float) -> np.ndarray:
    """Validates and clamps small floating-point noise in a probability array.

    Rejects genuinely invalid values (NaN, Infinity, or values more
    negative than ``-tolerance``) but clamps harmless negative noise
    (e.g. ``-1e-15``) up to exactly ``0.0`` so downstream statistics
    are not corrupted by float error.

    Args:
        array: Raw probability array (not mutated).
        tolerance: Absolute tolerance for the negativity check/clamp.

    Returns:
        A new array with tiny negative noise clamped to zero.

    Raises:
        InvalidMetricsInputError: If any value is NaN, Infinity, or
            more negative than ``-tolerance``.
    """
    if array.size == 0:
        raise InvalidMetricsInputError("probabilities must not be empty.")
    if np.any(np.isnan(array)):
        raise InvalidMetricsInputError("probabilities must not contain NaN values.")
    if np.any(np.isinf(array)):
        raise InvalidMetricsInputError("probabilities must not contain infinite values.")
    if np.any(array < -tolerance):
        bad = array[array < -tolerance]
        raise InvalidMetricsInputError(
            f"probabilities must not be negative; found value(s) {bad.tolist()}."
        )
    return np.clip(array, 0.0, None)


def _basis_label(index: int, num_qubits: int) -> str:
    """Returns the ket-notation label for a basis state (e.g. ``"|01>"``)."""
    return f"|{format(index, f'0{num_qubits}b')}>"


# ==========================================================================
# Internal helpers -- circuit / operation duck typing
# ==========================================================================
_MISSING = object()


def _get_field(source: Any, *names: str, default: Any = _MISSING) -> Any:
    """Fetches the first present value among several attribute/key names.

    Args:
        source: A mapping or attribute-bearing object.
        *names: Candidate key/attribute names, tried in order.
        default: Value returned if none of ``names`` are found.

    Returns:
        The first found value, or ``default``.
    """
    for name in names:
        if isinstance(source, Mapping):
            if name in source:
                return source[name]
        elif hasattr(source, name):
            return getattr(source, name)
    return default


@dataclass(frozen=True)
class _OperationInfo:
    """Normalized, minimal view of one circuit operation, for internal use."""

    gate_name: str
    targets: Tuple[int, ...]
    controls: Tuple[int, ...]
    theta: Optional[float]

    @property
    def qubits(self) -> Tuple[int, ...]:
        """Controls followed by targets, matching the rest of QuantumSim."""
        return self.controls + self.targets

    @property
    def is_multi_qubit(self) -> bool:
        """Whether this operation touches more than one qubit."""
        return len(self.qubits) > 1

    @property
    def is_parameterized(self) -> bool:
        """Whether this operation carries a rotation/phase angle."""
        return self.theta is not None


def _gate_label(gate_ref: Any) -> str:
    """Best-effort human-readable label for a gate reference.

    Prefers a ``.symbol`` attribute (matching ``gates.Gate``), then
    ``.name``, then falls back to ``str(gate_ref)`` for a plain string
    or anything else.
    """
    if isinstance(gate_ref, str):
        return gate_ref
    for attribute in ("symbol", "name"):
        candidate = getattr(gate_ref, attribute, None)
        if isinstance(candidate, str) and candidate:
            return candidate
    return str(gate_ref)


def _operation_info(raw_op: Any, *, op_index: int) -> _OperationInfo:
    """Normalizes one raw circuit operation into an :class:`_OperationInfo`.

    Accepts the shapes documented in the module docstring's
    "Decoupling" section.

    Args:
        raw_op: The raw operation to normalize.
        op_index: Position of this operation, used only for error
            messages.

    Returns:
        The normalized :class:`_OperationInfo`.

    Raises:
        InvalidMetricsInputError: If ``raw_op`` does not match any
            supported shape, or its qubit indices are malformed.
    """
    if raw_op is None:
        raise InvalidMetricsInputError(f"Operation #{op_index} is None.")

    if isinstance(raw_op, (tuple, list)):
        if len(raw_op) < 2:
            raise InvalidMetricsInputError(
                f"Operation #{op_index} is a {len(raw_op)}-element "
                "tuple/list; expected at least (gate, targets)."
            )
        gate_ref = raw_op[0]
        targets = raw_op[1]
        controls = raw_op[2] if len(raw_op) > 2 and raw_op[2] else ()
        theta = raw_op[3] if len(raw_op) > 3 else None
    else:
        gate_ref = _get_field(raw_op, "gate_name", "gate", "symbol", default=None)
        targets = _get_field(raw_op, "targets", "target_qubits", default=None)
        controls = _get_field(raw_op, "controls", "control_qubits", default=()) or ()
        theta = _get_field(raw_op, "theta", default=None)
        if gate_ref is None or targets is None:
            raise InvalidMetricsInputError(
                f"Operation #{op_index} ({raw_op!r}) does not expose a "
                "resolvable gate and/or target-qubit field."
            )

    gate_name = _gate_label(gate_ref)
    if not gate_name:
        raise InvalidMetricsInputError(f"Operation #{op_index} has an empty gate name.")

    try:
        targets_tuple = tuple(int(t) for t in targets)
        controls_tuple = tuple(int(c) for c in controls)
    except (TypeError, ValueError) as exc:
        raise InvalidMetricsInputError(
            f"Operation #{op_index} (gate={gate_name!r}) has non-integer "
            f"qubit indices: {exc}"
        ) from exc

    if not targets_tuple:
        raise InvalidMetricsInputError(
            f"Operation #{op_index} (gate={gate_name!r}) has no target qubits."
        )

    theta_value: Optional[float] = None
    if theta is not None:
        if isinstance(theta, bool) or not isinstance(theta, Real):
            raise InvalidMetricsInputError(
                f"Operation #{op_index} (gate={gate_name!r}) has a "
                f"non-numeric theta: {theta!r}."
            )
        theta_value = float(theta)

    return _OperationInfo(
        gate_name=gate_name, targets=targets_tuple, controls=controls_tuple, theta=theta_value
    )


def _extract_operations(
    circuit: Any, num_qubits: Optional[int] = None
) -> Tuple[int, List[_OperationInfo]]:
    """Extracts ``(num_qubits, operations)`` from a circuit-like object.

    Args:
        circuit: Either an object exposing ``.num_qubits`` and
            ``.operations`` (see :class:`CircuitLike`), or a plain
            ``list``/``tuple`` of raw operations.
        num_qubits: Explicit register size. Required when ``circuit``
            is a plain list/tuple (no ``.num_qubits`` to infer from);
            when both are supplied, they must agree.

    Returns:
        A ``(num_qubits, operations)`` tuple, with ``operations`` fully
        normalized into :class:`_OperationInfo` instances.

    Raises:
        InvalidMetricsInputError: If ``circuit`` is ``None``, if
            ``num_qubits`` cannot be determined, if ``num_qubits`` is
            not a positive int, or if any operation is malformed or
            references a qubit outside ``[0, num_qubits)``.
    """
    if circuit is None:
        raise InvalidMetricsInputError("circuit must not be None.")

    inferred_num_qubits = _get_field(circuit, "num_qubits", default=None)
    if num_qubits is not None and inferred_num_qubits is not None:
        if int(num_qubits) != int(inferred_num_qubits):
            raise InvalidMetricsInputError(
                f"num_qubits={num_qubits} does not match the circuit's own "
                f"num_qubits={inferred_num_qubits}."
            )
    resolved_num_qubits = num_qubits if num_qubits is not None else inferred_num_qubits
    if resolved_num_qubits is None:
        raise InvalidMetricsInputError(
            "Could not determine num_qubits: the circuit exposes no "
            "'num_qubits' attribute and none was supplied explicitly."
        )
    resolved_num_qubits = _validate_positive_int(resolved_num_qubits, "num_qubits")

    if isinstance(circuit, (list, tuple)):
        raw_operations: Iterable[Any] = circuit
    else:
        raw_operations = _get_field(circuit, "operations", "instructions", "gates", default=None)
        if raw_operations is None:
            raise InvalidMetricsInputError(
                "circuit does not expose an 'operations'/'instructions'/"
                "'gates' attribute, and is not itself a list/tuple of "
                "operations."
            )

    operations: List[_OperationInfo] = []
    for index, raw_op in enumerate(raw_operations):
        info = _operation_info(raw_op, op_index=index)
        for qubit in info.qubits:
            if not 0 <= qubit < resolved_num_qubits:
                raise InvalidMetricsInputError(
                    f"Operation #{index} (gate={info.gate_name!r}) "
                    f"references qubit {qubit}, out of range for a "
                    f"{resolved_num_qubits}-qubit register."
                )
        operations.append(info)

    return resolved_num_qubits, operations


def _compute_depth(num_qubits: int, operations: Sequence[_OperationInfo]) -> int:
    """Computes circuit depth via greedy layer scheduling.

    Packs operations that act on disjoint qubits into the same layer:
    each operation starts in the layer right after the latest layer any
    of its qubits were last used in. This mirrors
    ``simulator.circuit.Circuit.circuit_depth``, recomputed here
    independently so ``metrics.py`` never depends on that module.

    Args:
        num_qubits: Size of the qubit register.
        operations: The circuit's operations, in execution order.

    Returns:
        The number of layers required, ``0`` for an empty circuit.
    """
    next_free_layer = [0] * num_qubits
    max_layer_used = 0
    for op in operations:
        qubits = op.qubits
        start_layer = max((next_free_layer[q] for q in qubits), default=0)
        finish_layer = start_layer + 1
        for q in qubits:
            next_free_layer[q] = finish_layer
        max_layer_used = max(max_layer_used, finish_layer)
    return max_layer_used


# ==========================================================================
# Circuit metrics
# ==========================================================================
def compute_gate_frequency(circuit: Any, num_qubits: Optional[int] = None) -> Dict[str, int]:
    """Computes how many times each gate name/symbol appears in a circuit.

    Args:
        circuit: A circuit-like object or list of raw operations (see
            the module docstring's "Decoupling" section).
        num_qubits: Explicit register size, required only when
            ``circuit`` cannot supply its own ``num_qubits``.

    Returns:
        A dict mapping gate name/symbol to occurrence count, e.g.
        ``{"H": 4, "CNOT": 3}``.

    Raises:
        InvalidMetricsInputError: See :func:`_extract_operations`.

    Example:
        >>> ops = [("H", [0]), ("H", [1]), ("CNOT", [1], [0])]
        >>> compute_gate_frequency(ops, num_qubits=2)
        {'H': 2, 'CNOT': 1}
    """
    _, operations = _extract_operations(circuit, num_qubits)
    counts = Counter(op.gate_name for op in operations)
    return dict(counts)


def most_common_gate(gate_counts: Mapping[str, int]) -> Optional[Tuple[str, int]]:
    """Returns the ``(gate_name, count)`` of the most frequently used gate.

    Args:
        gate_counts: A mapping of gate name to occurrence count, as
            returned by :func:`compute_gate_frequency`.

    Returns:
        The most common ``(gate_name, count)`` pair, or ``None`` if
        ``gate_counts`` is empty. Ties are broken by first-seen
        insertion order (mirrors ``collections.Counter.most_common``).
    """
    if not gate_counts:
        return None
    return Counter(gate_counts).most_common(1)[0]


def unique_gate_types(gate_counts: Mapping[str, int]) -> int:
    """Returns the number of distinct gate names/symbols in ``gate_counts``."""
    return len(gate_counts)


def single_vs_multi_qubit_ratio(metrics: CircuitMetrics) -> Optional[float]:
    """Computes the ratio of single-qubit to multi-qubit gates.

    Args:
        metrics: A :class:`CircuitMetrics` instance.

    Returns:
        ``single_qubit_gates / multi_qubit_gates``, or ``None`` if
        ``multi_qubit_gates`` is zero (an undefined ratio, rather than
        a ``ZeroDivisionError`` or a misleading ``0.0``/``inf``).
    """
    if metrics.multi_qubit_gates == 0:
        return None
    return metrics.single_qubit_gates / metrics.multi_qubit_gates


def average_gates_per_qubit(metrics: CircuitMetrics) -> float:
    """Computes the average number of gate applications per qubit.

    Args:
        metrics: A :class:`CircuitMetrics` instance.

    Returns:
        ``gate_count / num_qubits``, or ``0.0`` if ``num_qubits`` is
        zero (defensively; ``num_qubits`` is always >= 1 in practice).
    """
    return _safe_divide(metrics.gate_count, metrics.num_qubits)


def compute_circuit_metrics(circuit: Any, num_qubits: Optional[int] = None) -> CircuitMetrics:
    """Computes structural metrics for a quantum circuit.

    This never executes, validates the physics of, or mutates
    ``circuit`` -- it only inspects the gate/qubit structure already
    present on it. See the module docstring's "Decoupling" section for
    every accepted shape of ``circuit``.

    Args:
        circuit: A circuit-like object (e.g. a
            ``simulator.circuit.Circuit``) or a plain list/tuple of raw
            operations.
        num_qubits: Explicit register size, required only when
            ``circuit`` cannot supply its own ``num_qubits`` (e.g. a
            bare list of operations).

    Returns:
        A populated :class:`CircuitMetrics`.

    Raises:
        InvalidMetricsInputError: If ``circuit`` is ``None``, empty of
            a determinable qubit count, or contains a malformed/
            out-of-range operation.

    Example:
        >>> ops = [("H", [0]), ("CNOT", [1], [0])]
        >>> m = compute_circuit_metrics(ops, num_qubits=2)
        >>> m.gate_count, m.circuit_depth, m.active_qubits
        (2, 2, 2)
    """
    resolved_num_qubits, operations = _extract_operations(circuit, num_qubits)

    gate_counts: Counter[str] = Counter()
    single_count = 0
    multi_count = 0
    parameterized_count = 0
    qubit_usage = [0] * resolved_num_qubits

    for op in operations:
        gate_counts[op.gate_name] += 1
        if op.is_multi_qubit:
            multi_count += 1
        else:
            single_count += 1
        if op.is_parameterized:
            parameterized_count += 1
        for qubit in op.qubits:
            qubit_usage[qubit] += 1

    active_indices = [q for q, count in enumerate(qubit_usage) if count > 0]
    active_qubits = len(active_indices)
    unused_qubits = resolved_num_qubits - active_qubits
    utilization_percentage = _safe_divide(100.0 * active_qubits, resolved_num_qubits)
    depth = _compute_depth(resolved_num_qubits, operations)

    logger.debug(
        "compute_circuit_metrics: %d qubit(s), %d gate(s), depth=%d.",
        resolved_num_qubits, len(operations), depth,
    )

    return CircuitMetrics(
        num_qubits=resolved_num_qubits,
        gate_count=len(operations),
        circuit_depth=depth,
        single_qubit_gates=single_count,
        multi_qubit_gates=multi_count,
        parameterized_gates=parameterized_count,
        unique_gate_types=len(gate_counts),
        active_qubits=active_qubits,
        unused_qubits=unused_qubits,
        utilization_percentage=utilization_percentage,
        gate_counts=dict(gate_counts),
        active_qubit_indices=active_indices,
    )


# ==========================================================================
# Execution metrics
# ==========================================================================
def compute_execution_metrics(
    execution_time: float,
    gates_executed: int,
    steps_executed: int,
    *,
    peak_memory: Optional[int] = None,
    success: bool = True,
) -> ExecutionMetrics:
    """Computes performance metrics for a single simulation run.

    Never divides by zero: rate/average fields default to ``0.0``
    whenever their denominator is zero (e.g. an execution that failed
    before running any gates).

    Args:
        execution_time: Wall-clock time, in seconds, spent executing.
        gates_executed: Number of gate operations actually applied.
        steps_executed: Number of discrete steps executed.
        peak_memory: Approximate peak memory usage, in bytes, if
            available.
        success: Whether the run completed without error.

    Returns:
        A populated :class:`ExecutionMetrics`.

    Raises:
        InvalidMetricsInputError: If ``execution_time`` is negative/
            non-finite, or ``gates_executed``/``steps_executed`` is
            negative or not an ``int``.

    Example:
        >>> m = compute_execution_metrics(0.5, gates_executed=100, steps_executed=100)
        >>> m.gates_per_second
        200.0
    """
    execution_time = _validate_non_negative_real(execution_time, "execution_time")
    if isinstance(gates_executed, bool) or not isinstance(gates_executed, (int, np.integer)):
        raise InvalidMetricsInputError(
            f"gates_executed must be an int, got {type(gates_executed).__name__}."
        )
    if isinstance(steps_executed, bool) or not isinstance(steps_executed, (int, np.integer)):
        raise InvalidMetricsInputError(
            f"steps_executed must be an int, got {type(steps_executed).__name__}."
        )
    if gates_executed < 0:
        raise InvalidMetricsInputError(f"gates_executed must be non-negative, got {gates_executed}.")
    if steps_executed < 0:
        raise InvalidMetricsInputError(f"steps_executed must be non-negative, got {steps_executed}.")
    if peak_memory is not None:
        if isinstance(peak_memory, bool) or not isinstance(peak_memory, (int, np.integer)):
            raise InvalidMetricsInputError(
                f"peak_memory must be an int or None, got {type(peak_memory).__name__}."
            )
        if peak_memory < 0:
            raise InvalidMetricsInputError(f"peak_memory must be non-negative, got {peak_memory}.")
        peak_memory = int(peak_memory)

    gates_executed = int(gates_executed)
    steps_executed = int(steps_executed)

    gates_per_second = _safe_divide(gates_executed, execution_time)
    average_time_per_gate = _safe_divide(execution_time, gates_executed)
    average_time_per_step = _safe_divide(execution_time, steps_executed)

    logger.debug(
        "compute_execution_metrics: time=%.6fs, gates=%d, steps=%d, success=%s.",
        execution_time, gates_executed, steps_executed, success,
    )

    return ExecutionMetrics(
        execution_time=execution_time,
        gates_executed=gates_executed,
        steps_executed=steps_executed,
        gates_per_second=gates_per_second,
        peak_memory=peak_memory,
        average_time_per_gate=average_time_per_gate,
        average_time_per_step=average_time_per_step,
        success=bool(success),
    )


def compute_execution_metrics_from_stats(stats: Mapping[str, Any]) -> ExecutionMetrics:
    """Builds :class:`ExecutionMetrics` from a simulator "statistics" mapping.

    Convenience wrapper for the dict shape produced by
    ``simulator.simulator.QuantumSimulator.statistics()`` (or anything
    with the same keys), so callers do not need to unpack it by hand.

    Args:
        stats: A mapping with (at least) ``execution_time_seconds``,
            ``num_gates`` or ``steps_executed``, and optionally
            ``memory_usage_bytes``.

    Returns:
        A populated :class:`ExecutionMetrics`.

    Raises:
        InvalidMetricsInputError: If required keys are missing or
            malformed.
    """
    if stats is None:
        raise InvalidMetricsInputError("stats must not be None.")

    execution_time = _get_field(stats, "execution_time_seconds", "execution_time", default=None)
    if execution_time is None:
        raise InvalidMetricsInputError("stats is missing 'execution_time_seconds'.")

    steps_executed = _get_field(stats, "steps_executed", default=None)
    gates_executed = _get_field(stats, "gates_executed", "num_gates", default=None)
    if gates_executed is None:
        gates_executed = steps_executed if steps_executed is not None else 0
    if steps_executed is None:
        steps_executed = gates_executed

    peak_memory = _get_field(stats, "memory_usage_bytes", "peak_memory", default=None)
    success = _get_field(stats, "success", default=True)

    return compute_execution_metrics(
        execution_time,
        gates_executed=gates_executed,
        steps_executed=steps_executed,
        peak_memory=peak_memory,
        success=success,
    )


# ==========================================================================
# State vector metrics
# ==========================================================================
def compute_state_metrics(
    amplitudes: Union[np.ndarray, Sequence[complex]],
    *,
    tolerance: float = DEFAULT_TOLERANCE,
) -> StateMetrics:
    """Computes descriptive metrics for a quantum state vector.

    The input is never modified -- a local, read-only copy is used for
    every computation.

    Args:
        amplitudes: A complex amplitude sequence (or a NumPy array)
            whose length is a power of two.
        tolerance: Absolute tolerance used for "is this amplitude's
            probability effectively zero" checks.

    Returns:
        A populated :class:`StateMetrics`.

    Raises:
        InvalidMetricsInputError: If ``amplitudes`` is ``None``, empty,
            not a power-of-two length, or contains NaN/Infinity values.

    Example:
        >>> import numpy as np
        >>> m = compute_state_metrics(np.array([1.0, 0.0]))
        >>> m.most_probable_state, m.entropy
        ('|0>', 0.0)
    """
    if amplitudes is None:
        raise InvalidMetricsInputError("amplitudes must not be None.")

    array = np.array(amplitudes, dtype=complex, copy=True)
    if array.ndim != 1:
        raise InvalidMetricsInputError(
            f"amplitudes must be one-dimensional, got shape {array.shape}."
        )
    if array.size == 0:
        raise InvalidMetricsInputError("amplitudes must not be empty.")
    dimension = array.size
    num_qubits = math.log2(dimension)
    if not num_qubits.is_integer():
        raise InvalidMetricsInputError(
            f"amplitude vector length {dimension} is not a power of two."
        )
    num_qubits = int(num_qubits)

    if np.any(np.isnan(array)) or np.any(np.isinf(array)):
        raise InvalidMetricsInputError("amplitudes must not contain NaN/Infinity values.")

    norm = float(np.linalg.norm(array))
    probabilities = np.abs(array) ** 2
    total_probability = float(np.sum(probabilities))
    if not math.isclose(total_probability, 1.0, abs_tol=1e-3):
        logger.warning(
            "compute_state_metrics: amplitude vector is far from normalized "
            "(sum |amplitude|^2 = %.6f); metrics are computed on the raw, "
            "un-renormalized probabilities.",
            total_probability,
        )

    nonzero_mask = probabilities > tolerance
    nonzero_amplitudes = int(np.count_nonzero(nonzero_mask))
    max_probability = float(np.max(probabilities))
    min_probability = float(np.min(probabilities[nonzero_mask])) if nonzero_amplitudes else 0.0
    most_probable_index = int(np.argmax(probabilities))
    entropy = shannon_entropy(probabilities)

    logger.debug(
        "compute_state_metrics: %d qubit(s), norm=%.6f, entropy=%.6f bits.",
        num_qubits, norm, entropy,
    )

    return StateMetrics(
        state_dimension=dimension,
        num_qubits=num_qubits,
        norm=norm,
        purity=1.0,
        entropy=entropy,
        nonzero_amplitudes=nonzero_amplitudes,
        max_probability=max_probability,
        min_probability=min_probability,
        most_probable_state=_basis_label(most_probable_index, num_qubits),
    )


# ==========================================================================
# Probability metrics
# ==========================================================================
def compute_probability_metrics(
    probabilities: Union[Sequence[float], Mapping[str, float]],
    *,
    tolerance: float = DEFAULT_TOLERANCE,
) -> ProbabilityMetrics:
    """Computes descriptive metrics for a discrete probability distribution.

    The input is never modified. Small negative floating-point noise
    (within ``tolerance``) is clamped to zero before computing
    statistics; anything more negative than that is rejected outright,
    as are NaN and Infinity values.

    Args:
        probabilities: Either a plain sequence of probabilities (default
            labels ``"state_0"``, ``"state_1"``, ... are generated), or
            a mapping from label (e.g. ``"|01>"``) to probability.
        tolerance: Absolute tolerance for the negative-value clamp/
            rejection boundary and for "nonzero" classification.

    Returns:
        A populated :class:`ProbabilityMetrics`.

    Raises:
        InvalidMetricsInputError: If ``probabilities`` is ``None``,
            empty, or contains NaN/Infinity/negative (beyond tolerance)
            values.

    Example:
        >>> m = compute_probability_metrics({"|00>": 0.5, "|11>": 0.5})
        >>> m.entropy, m.normalization_error
        (1.0, 0.0)
    """
    if probabilities is None:
        raise InvalidMetricsInputError("probabilities must not be None.")

    if isinstance(probabilities, Mapping):
        labels = list(probabilities.keys())
        values = list(probabilities.values())
    else:
        values = list(probabilities)
        labels = [f"state_{i}" for i in range(len(values))]

    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise InvalidMetricsInputError(f"probabilities must contain only real numbers: {exc}") from exc

    clamped = _clamp_probabilities(array, tolerance=tolerance)

    normalization_error = float(abs(np.sum(clamped) - 1.0))
    number_of_states = int(clamped.size)
    nonzero_mask = clamped > tolerance
    nonzero_states = int(np.count_nonzero(nonzero_mask))
    entropy = shannon_entropy(clamped)
    max_probability = float(np.max(clamped))
    min_probability = float(np.min(clamped[nonzero_mask])) if nonzero_states else 0.0
    average_probability = float(np.mean(clamped))
    std_probability = float(np.std(clamped))
    most_probable_index = int(np.argmax(clamped))
    most_probable_state = labels[most_probable_index]

    logger.debug(
        "compute_probability_metrics: %d state(s), entropy=%.6f bits, "
        "normalization_error=%.2e.",
        number_of_states, entropy, normalization_error,
    )

    return ProbabilityMetrics(
        number_of_states=number_of_states,
        nonzero_states=nonzero_states,
        entropy=entropy,
        max_probability=max_probability,
        min_probability=min_probability,
        average_probability=average_probability,
        std_probability=std_probability,
        normalization_error=normalization_error,
        most_probable_state=most_probable_state,
    )


# ==========================================================================
# Circuit complexity score
# ==========================================================================
def compute_complexity_score(
    metrics: CircuitMetrics, weights: Optional[Mapping[str, float]] = None
) -> ComplexityScore:
    """Computes a project-defined circuit complexity score.

    **This is a QuantumSim-specific analytical heuristic, not a
    scientifically standardized measure of quantum circuit complexity**
    (such a single universal measure does not exist in the literature;
    real complexity is multi-dimensional -- depth, gate count, qubit
    count, entangling-gate count, and connectivity all matter
    differently depending on the target hardware/use case). It is
    provided as a simple, deterministic, explainable score for
    QuantumSim's own UI/reporting, not as a research-grade metric.

    Formula::

        score = w_gates    * gate_count
              + w_depth    * circuit_depth
              + w_multi    * multi_qubit_gates
              + w_param    * parameterized_gates
              + w_qubits   * num_qubits

    with default weights (see :data:`DEFAULT_COMPLEXITY_WEIGHTS`)::

        w_gates  = 1.0   w_depth = 2.0   w_multi = 3.0
        w_param  = 1.5   w_qubits = 1.0

    Depth and multi-qubit gates are weighted most heavily because they
    are, informally, the strongest drivers of simulation cost and
    real-hardware noise sensitivity (depth sets the minimum coherence
    time required; multi-qubit/entangling gates are typically the
    highest-error operations on real devices). These weights are
    intentionally simple and fully overridable -- there is no claim
    that these specific coefficients are optimal or empirically
    derived.

    Args:
        metrics: A :class:`CircuitMetrics` instance.
        weights: Optional overrides merged on top of
            :data:`DEFAULT_COMPLEXITY_WEIGHTS`. Unknown keys are
            ignored; missing keys keep their default value.

    Returns:
        A :class:`ComplexityScore` with the total score and a
        per-term breakdown.

    Example:
        >>> cm = CircuitMetrics(
        ...     num_qubits=2, gate_count=2, circuit_depth=2,
        ...     single_qubit_gates=1, multi_qubit_gates=1,
        ...     parameterized_gates=0, unique_gate_types=2,
        ...     active_qubits=2, unused_qubits=0, utilization_percentage=100.0,
        ... )
        >>> compute_complexity_score(cm).total_score
        11.0
    """
    resolved_weights = dict(DEFAULT_COMPLEXITY_WEIGHTS)
    if weights:
        resolved_weights.update({key: float(value) for key, value in weights.items() if key in resolved_weights})

    breakdown = {
        "gate_count": metrics.gate_count * resolved_weights["gate_count"],
        "circuit_depth": metrics.circuit_depth * resolved_weights["circuit_depth"],
        "multi_qubit_gates": metrics.multi_qubit_gates * resolved_weights["multi_qubit_gates"],
        "parameterized_gates": metrics.parameterized_gates * resolved_weights["parameterized_gates"],
        "num_qubits": metrics.num_qubits * resolved_weights["num_qubits"],
    }
    total_score = float(sum(breakdown.values()))

    logger.debug("compute_complexity_score: total_score=%.4f, breakdown=%s.", total_score, breakdown)

    return ComplexityScore(total_score=total_score, breakdown=breakdown, weights=resolved_weights)


# ==========================================================================
# Optimization / comparison metrics
# ==========================================================================
def compare_circuits(original: CircuitMetrics, optimized: CircuitMetrics) -> CircuitComparisonResult:
    """Compares an "original" circuit's metrics against an "optimized" one.

    Args:
        original: Metrics of the circuit before optimization.
        optimized: Metrics of the circuit after optimization.

    Returns:
        A :class:`CircuitComparisonResult` summarizing the differences.
        Percentage fields are ``0.0`` (never a division error) when the
        original value being compared against was zero.

    Raises:
        InvalidMetricsInputError: If either argument is ``None``.

    Example:
        >>> before = CircuitMetrics(
        ...     num_qubits=2, gate_count=4, circuit_depth=4,
        ...     single_qubit_gates=3, multi_qubit_gates=1,
        ...     parameterized_gates=0, unique_gate_types=2,
        ...     active_qubits=2, unused_qubits=0, utilization_percentage=100.0,
        ... )
        >>> after = CircuitMetrics(
        ...     num_qubits=2, gate_count=2, circuit_depth=2,
        ...     single_qubit_gates=1, multi_qubit_gates=1,
        ...     parameterized_gates=0, unique_gate_types=2,
        ...     active_qubits=2, unused_qubits=0, utilization_percentage=100.0,
        ... )
        >>> result = compare_circuits(before, after)
        >>> result.gates_removed, result.gate_reduction_percentage
        (2, 50.0)
    """
    if original is None or optimized is None:
        raise InvalidMetricsInputError("original and optimized must not be None.")

    gates_removed = original.gate_count - optimized.gate_count
    gate_reduction_percentage = _safe_divide(100.0 * gates_removed, original.gate_count)

    depth_reduction = original.circuit_depth - optimized.circuit_depth
    depth_reduction_percentage = _safe_divide(100.0 * depth_reduction, original.circuit_depth)

    qubit_usage_change = optimized.active_qubits - original.active_qubits

    return CircuitComparisonResult(
        original_gate_count=original.gate_count,
        optimized_gate_count=optimized.gate_count,
        gates_removed=gates_removed,
        gate_reduction_percentage=gate_reduction_percentage,
        original_depth=original.circuit_depth,
        optimized_depth=optimized.circuit_depth,
        depth_reduction=depth_reduction,
        depth_reduction_percentage=depth_reduction_percentage,
        qubit_usage_change=qubit_usage_change,
    )


def _compare_probability_distributions(
    baseline: Mapping[str, float],
    candidate: Mapping[str, float],
    *,
    tolerance: float,
) -> Tuple[bool, float]:
    """Compares two label->probability mappings.

    Args:
        baseline: The reference distribution.
        candidate: The distribution to compare against ``baseline``.
        tolerance: Absolute tolerance for per-outcome equality.

    Returns:
        A ``(match, max_difference)`` tuple: whether every shared and
        exclusive outcome matches within tolerance, and the largest
        absolute per-outcome probability difference observed.
    """
    all_labels = set(baseline) | set(candidate)
    max_difference = 0.0
    match = True
    for label in all_labels:
        p_baseline = float(baseline.get(label, 0.0))
        p_candidate = float(candidate.get(label, 0.0))
        difference = abs(p_baseline - p_candidate)
        max_difference = max(max_difference, difference)
        if difference > tolerance:
            match = False
    return match, max_difference


def compare_simulations(
    baseline: SimulationSnapshot,
    candidate: SimulationSnapshot,
    *,
    tolerance: float = DEFAULT_TOLERANCE,
) -> SimulationComparisonResult:
    """Compares two simulation runs captured as :class:`SimulationSnapshot`.

    Every output field is computed only when the relevant data is
    present on *both* snapshots; otherwise it is left as ``None`` so
    "not compared" is never confused with "found to be zero/equal".

    Args:
        baseline: The reference run.
        candidate: The run being compared against ``baseline``.
        tolerance: Absolute tolerance used for the probability-
            distribution and norm comparisons.

    Returns:
        A populated :class:`SimulationComparisonResult`.

    Raises:
        InvalidMetricsInputError: If either argument is ``None``.
    """
    if baseline is None or candidate is None:
        raise InvalidMetricsInputError("baseline and candidate must not be None.")

    execution_time_delta = None
    if baseline.execution_metrics is not None and candidate.execution_metrics is not None:
        execution_time_delta = (
            candidate.execution_metrics.execution_time - baseline.execution_metrics.execution_time
        )

    gate_count_delta = None
    circuit_depth_delta = None
    if baseline.circuit_metrics is not None and candidate.circuit_metrics is not None:
        gate_count_delta = candidate.circuit_metrics.gate_count - baseline.circuit_metrics.gate_count
        circuit_depth_delta = (
            candidate.circuit_metrics.circuit_depth - baseline.circuit_metrics.circuit_depth
        )

    memory_delta = None
    if (
        baseline.execution_metrics is not None
        and candidate.execution_metrics is not None
        and baseline.execution_metrics.peak_memory is not None
        and candidate.execution_metrics.peak_memory is not None
    ):
        memory_delta = candidate.execution_metrics.peak_memory - baseline.execution_metrics.peak_memory

    statevector_norm_delta = None
    if baseline.state_metrics is not None and candidate.state_metrics is not None:
        statevector_norm_delta = candidate.state_metrics.norm - baseline.state_metrics.norm

    probability_distributions_match = None
    max_probability_difference = None
    if baseline.probabilities is not None and candidate.probabilities is not None:
        probability_distributions_match, max_probability_difference = _compare_probability_distributions(
            baseline.probabilities, candidate.probabilities, tolerance=tolerance
        )

    return SimulationComparisonResult(
        execution_time_delta=execution_time_delta,
        gate_count_delta=gate_count_delta,
        circuit_depth_delta=circuit_depth_delta,
        memory_delta=memory_delta,
        statevector_norm_delta=statevector_norm_delta,
        probability_distributions_match=probability_distributions_match,
        max_probability_difference=max_probability_difference,
    )


# ==========================================================================
# MetricAnalyzer -- facade / aggregation / serialization
# ==========================================================================
class MetricAnalyzer:
    """Aggregates individual metrics objects into one reportable unit.

    ``MetricAnalyzer`` does not compute anything itself beyond simple
    aggregation -- every heavy-lifting computation belongs to the
    module-level ``compute_*`` functions. This class exists purely to
    give the frontend/API layer one object to build, hold, and
    serialize instead of juggling four separate dataclasses.

    Attributes:
        circuit_metrics: Structural circuit metrics, if computed.
        execution_metrics: Execution performance metrics, if computed.
        state_metrics: State vector metrics, if computed.
        probability_metrics: Probability distribution metrics, if
            computed.
        complexity_score: Circuit complexity score, if computed.
    """

    def __init__(
        self,
        *,
        circuit_metrics: Optional[CircuitMetrics] = None,
        execution_metrics: Optional[ExecutionMetrics] = None,
        state_metrics: Optional[StateMetrics] = None,
        probability_metrics: Optional[ProbabilityMetrics] = None,
        complexity_score: Optional[ComplexityScore] = None,
    ) -> None:
        """Initializes an analyzer from zero or more already-computed metrics.

        Args:
            circuit_metrics: See class docstring.
            execution_metrics: See class docstring.
            state_metrics: See class docstring.
            probability_metrics: See class docstring.
            complexity_score: See class docstring.
        """
        self.circuit_metrics = circuit_metrics
        self.execution_metrics = execution_metrics
        self.state_metrics = state_metrics
        self.probability_metrics = probability_metrics
        self.complexity_score = complexity_score

    # ------------------------------------------------------------ builders
    @classmethod
    def from_sources(
        cls,
        *,
        circuit: Any = None,
        num_qubits: Optional[int] = None,
        execution_time: Optional[float] = None,
        gates_executed: Optional[int] = None,
        steps_executed: Optional[int] = None,
        peak_memory: Optional[int] = None,
        execution_success: bool = True,
        amplitudes: Optional[Union[np.ndarray, Sequence[complex]]] = None,
        probabilities: Optional[Union[Sequence[float], Mapping[str, float]]] = None,
        complexity_weights: Optional[Mapping[str, float]] = None,
    ) -> "MetricAnalyzer":
        """Builds a :class:`MetricAnalyzer` directly from raw inputs.

        Every argument is optional; only the metrics whose inputs are
        supplied get computed. This is the most convenient entry point
        for callers that just have "some raw data" and want a single
        analyzer object back.

        Args:
            circuit: Passed to :func:`compute_circuit_metrics`, if given.
            num_qubits: Passed to :func:`compute_circuit_metrics`, if
                ``circuit`` is given.
            execution_time: Passed to :func:`compute_execution_metrics`,
                if given (together with ``gates_executed``).
            gates_executed: See :func:`compute_execution_metrics`.
            steps_executed: See :func:`compute_execution_metrics`
                (defaults to ``gates_executed`` if omitted).
            peak_memory: See :func:`compute_execution_metrics`.
            execution_success: See :func:`compute_execution_metrics`.
            amplitudes: Passed to :func:`compute_state_metrics`, if given.
            probabilities: Passed to :func:`compute_probability_metrics`,
                if given.
            complexity_weights: Passed to :func:`compute_complexity_score`
                (only used if ``circuit`` was also given).

        Returns:
            A new :class:`MetricAnalyzer` with every requested metric
            populated.
        """
        circuit_metrics = None
        complexity_score = None
        if circuit is not None:
            circuit_metrics = compute_circuit_metrics(circuit, num_qubits)
            complexity_score = compute_complexity_score(circuit_metrics, complexity_weights)

        execution_metrics = None
        if execution_time is not None and gates_executed is not None:
            execution_metrics = compute_execution_metrics(
                execution_time,
                gates_executed=gates_executed,
                steps_executed=steps_executed if steps_executed is not None else gates_executed,
                peak_memory=peak_memory,
                success=execution_success,
            )

        state_metrics = compute_state_metrics(amplitudes) if amplitudes is not None else None
        probability_metrics = (
            compute_probability_metrics(probabilities) if probabilities is not None else None
        )

        return cls(
            circuit_metrics=circuit_metrics,
            execution_metrics=execution_metrics,
            state_metrics=state_metrics,
            probability_metrics=probability_metrics,
            complexity_score=complexity_score,
        )

    # ------------------------------------------------------------ summary
    def summary(self) -> Dict[str, Any]:
        """Builds a frontend-friendly summary dictionary.

        Returns:
            A dict with at most the keys ``"circuit"``, ``"execution"``,
            ``"state"``, ``"probability"``, and ``"complexity"`` --
            only the metrics that were actually computed are included,
            each as a plain, JSON-safe dictionary (never a NumPy value
            or a dataclass instance).
        """
        result: Dict[str, Any] = {}
        if self.circuit_metrics is not None:
            result["circuit"] = self.circuit_metrics.to_dict()
        if self.execution_metrics is not None:
            result["execution"] = self.execution_metrics.to_dict()
        if self.state_metrics is not None:
            result["state"] = self.state_metrics.to_dict()
        if self.probability_metrics is not None:
            result["probability"] = self.probability_metrics.to_dict()
        if self.complexity_score is not None:
            result["complexity"] = self.complexity_score.to_dict()
        return result

    # ------------------------------------------------------------ serialization
    def to_dict(self) -> Dict[str, Any]:
        """Serializes this analyzer into a JSON-safe dictionary.

        Returns:
            ``{"schema_version": SCHEMA_VERSION, **self.summary()}``.
        """
        return {"schema_version": SCHEMA_VERSION, **self.summary()}

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        """Serializes this analyzer to a JSON string.

        Args:
            indent: Indentation passed to ``json.dumps``. Defaults to
                ``2`` for readability; pass ``None`` for compact output.

        Returns:
            A JSON string equivalent to ``json.dumps(self.to_dict())``.
        """
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MetricAnalyzer":
        """Reconstructs a :class:`MetricAnalyzer` from :meth:`to_dict` output.

        Args:
            data: A mapping as produced by :meth:`to_dict` (an optional
                ``"schema_version"`` key is accepted but ignored).

        Returns:
            The reconstructed :class:`MetricAnalyzer`.

        Raises:
            InvalidMetricsInputError: If ``data`` is ``None`` or not a
                mapping.
        """
        if data is None or not isinstance(data, Mapping):
            raise InvalidMetricsInputError("data must be a mapping produced by to_dict().")

        return cls(
            circuit_metrics=_dataclass_from_dict(CircuitMetrics, data.get("circuit")),
            execution_metrics=_dataclass_from_dict(ExecutionMetrics, data.get("execution")),
            state_metrics=_dataclass_from_dict(StateMetrics, data.get("state")),
            probability_metrics=_dataclass_from_dict(ProbabilityMetrics, data.get("probability")),
            complexity_score=_dataclass_from_dict(ComplexityScore, data.get("complexity")),
        )

    @classmethod
    def from_json(cls, payload: str) -> "MetricAnalyzer":
        """Reconstructs a :class:`MetricAnalyzer` from a JSON string.

        Args:
            payload: JSON text as produced by :meth:`to_json`.

        Returns:
            The reconstructed :class:`MetricAnalyzer`.

        Raises:
            json.JSONDecodeError: If ``payload`` is not valid JSON.
            InvalidMetricsInputError: If the decoded payload is not a
                mapping.
        """
        return cls.from_dict(json.loads(payload))

    def __repr__(self) -> str:
        present = [
            name
            for name, value in (
                ("circuit", self.circuit_metrics),
                ("execution", self.execution_metrics),
                ("state", self.state_metrics),
                ("probability", self.probability_metrics),
                ("complexity", self.complexity_score),
            )
            if value is not None
        ]
        return f"MetricAnalyzer(populated={present})"


def _dataclass_from_dict(dataclass_type: type, data: Optional[Mapping[str, Any]]) -> Optional[Any]:
    """Reconstructs a frozen dataclass instance from a plain dict.

    Args:
        dataclass_type: The dataclass type to build (e.g.
            :class:`CircuitMetrics`).
        data: The dict to build it from, or ``None``.

    Returns:
        A new instance of ``dataclass_type``, or ``None`` if ``data``
        is ``None``.

    Raises:
        InvalidMetricsInputError: If ``data`` is missing a required
            field for ``dataclass_type``.
    """
    if data is None:
        return None
    if not is_dataclass(dataclass_type):
        raise MetricsCalculationError(f"{dataclass_type!r} is not a dataclass.")

    field_names = {f.name for f in fields(dataclass_type)}
    kwargs = {key: value for key, value in data.items() if key in field_names}
    try:
        return dataclass_type(**kwargs)
    except TypeError as exc:
        raise InvalidMetricsInputError(
            f"data is missing required field(s) for {dataclass_type.__name__}: {exc}"
        ) from exc


# ==========================================================================
# Optional visualization helpers (Plotly)
# ==========================================================================
def _require_plotly() -> Any:
    """Imports and returns ``plotly.graph_objects``, or raises MetricsError.

    Returns:
        The ``plotly.graph_objects`` module.

    Raises:
        MetricsError: If Plotly is not installed.
    """
    try:
        import plotly.graph_objects as go
    except ImportError as exc:
        raise MetricsError(
            "Plotly is required for this visualization helper but is not "
            "installed. Install it with 'pip install plotly', or use the "
            "plain to_dict()/to_json() metrics instead."
        ) from exc
    return go


def plot_gate_frequency(gate_counts: Mapping[str, int], *, title: str = "Gate Frequency") -> Any:
    """Renders a bar chart of gate usage frequency.

    Args:
        gate_counts: Mapping of gate name to occurrence count, as
            returned by :func:`compute_gate_frequency`.
        title: Chart title.

    Returns:
        A ``plotly.graph_objects.Figure``. The figure is returned, not
        displayed (no ``fig.show()`` is called) -- the caller decides
        how/whether to render it.

    Raises:
        MetricsError: If Plotly is not installed.
    """
    go = _require_plotly()
    labels = list(gate_counts.keys())
    values = list(gate_counts.values())
    figure = go.Figure(data=[go.Bar(x=labels, y=values)])
    figure.update_layout(title=title, xaxis_title="Gate", yaxis_title="Count")
    return figure


def plot_probability_distribution(
    probabilities: Mapping[str, float], *, title: str = "Probability Distribution"
) -> Any:
    """Renders a bar chart of a probability distribution.

    Args:
        probabilities: Mapping of ket label to probability.
        title: Chart title.

    Returns:
        A ``plotly.graph_objects.Figure``.

    Raises:
        MetricsError: If Plotly is not installed.
    """
    go = _require_plotly()
    labels = list(probabilities.keys())
    values = list(probabilities.values())
    figure = go.Figure(data=[go.Bar(x=labels, y=values)])
    figure.update_layout(title=title, xaxis_title="Basis state", yaxis_title="Probability")
    return figure


def plot_complexity_breakdown(
    score: ComplexityScore, *, title: str = "Circuit Complexity Breakdown"
) -> Any:
    """Renders a bar chart of a complexity score's per-term breakdown.

    Args:
        score: A :class:`ComplexityScore`, as returned by
            :func:`compute_complexity_score`.
        title: Chart title.

    Returns:
        A ``plotly.graph_objects.Figure``.

    Raises:
        MetricsError: If Plotly is not installed.
    """
    go = _require_plotly()
    labels = list(score.breakdown.keys())
    values = list(score.breakdown.values())
    figure = go.Figure(data=[go.Bar(x=labels, y=values)])
    figure.update_layout(
        title=f"{title} (total={score.total_score:.2f})",
        xaxis_title="Term",
        yaxis_title="Weighted contribution",
    )
    return figure


def plot_execution_time_comparison(
    results: Mapping[str, float], *, title: str = "Execution Time Comparison"
) -> Any:
    """Renders a bar chart comparing execution times across several runs.

    Args:
        results: Mapping of run label to execution time, in seconds.
        title: Chart title.

    Returns:
        A ``plotly.graph_objects.Figure``.

    Raises:
        MetricsError: If Plotly is not installed.
    """
    go = _require_plotly()
    labels = list(results.keys())
    values = list(results.values())
    figure = go.Figure(data=[go.Bar(x=labels, y=values)])
    figure.update_layout(title=title, xaxis_title="Run", yaxis_title="Execution time (s)")
    return figure


# ==========================================================================
# Public API
# ==========================================================================
__all__ = [
    # -- exceptions ----------------------------------------------------------
    "MetricsError",
    "InvalidMetricsInputError",
    "MetricsCalculationError",
    # -- constants -------------------------------------------------------------
    "SCHEMA_VERSION",
    "DEFAULT_TOLERANCE",
    "MAX_SUPPORTED_QUBITS",
    "DEFAULT_COMPLEXITY_WEIGHTS",
    # -- protocols ------------------------------------------------------------
    "CircuitLike",
    "OperationLike",
    # -- dataclasses ----------------------------------------------------------
    "CircuitMetrics",
    "ExecutionMetrics",
    "StateMetrics",
    "ProbabilityMetrics",
    "ComplexityScore",
    "CircuitComparisonResult",
    "SimulationSnapshot",
    "SimulationComparisonResult",
    # -- entropy / probability utilities ----------------------------------------
    "shannon_entropy",
    "is_normalized_distribution",
    # -- circuit metrics --------------------------------------------------------
    "compute_circuit_metrics",
    "compute_gate_frequency",
    "most_common_gate",
    "unique_gate_types",
    "single_vs_multi_qubit_ratio",
    "average_gates_per_qubit",
    # -- execution metrics ------------------------------------------------------
    "compute_execution_metrics",
    "compute_execution_metrics_from_stats",
    # -- state / probability metrics ---------------------------------------------
    "compute_state_metrics",
    "compute_probability_metrics",
    # -- complexity / comparison --------------------------------------------------
    "compute_complexity_score",
    "compare_circuits",
    "compare_simulations",
    # -- facade -----------------------------------------------------------------
    "MetricAnalyzer",
    # -- optional visualization ---------------------------------------------------
    "plot_gate_frequency",
    "plot_probability_distribution",
    "plot_complexity_breakdown",
    "plot_execution_time_comparison",
]
