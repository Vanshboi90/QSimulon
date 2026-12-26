"""simulator.py

Top-level orchestration layer for QuantumSim.

``QuantumSimulator`` is the single object the frontend (and any other
backend module) talks to. It coordinates -- but does not itself
implement -- the pieces that already know how to do the actual physics:

    * ``qubit.py`` / ``statevector.py``  -- the quantum state and the
      linear-algebra machinery for applying a unitary to it.
    * ``gates.py``                        -- gate *definitions* (matrix +
      metadata), looked up by name via ``get_gate``.
    * ``circuit.py`` (future integration) -- an ordered list of
      operations (gate + target/control qubits) to execute.
    * ``validator.py`` (future integration) -- structural validation of
      a loaded circuit before it is run.
    * ``gate_engine.py`` (future module)   -- will eventually own *how*
      a gate is applied to a state. Until it exists, ``simulator.py``
      applies gates itself using the primitives already available in
      ``gates.py`` and ``statevector.py``; see ``_apply_operation`` for
      the single seam that should be swapped over to delegate to
      ``gate_engine`` once it lands.

This module intentionally contains **no quantum mathematics** of its
own (no matrix construction, no tensor contractions). Its job is
sequencing, bookkeeping, validation, error handling, and serialization
for the frontend.

Scope:
    This project supports a maximum of 4 qubits (``QuantumSimulator.
    MAX_QUBITS``). This keeps the dense-statevector representation
    (``2 ** num_qubits`` complex amplitudes) and the accompanying
    execution-history snapshots cheap to store and copy.

Duck-typing note on ``circuit.py``:
    ``circuit.py`` is listed in the project structure but was not
    available at the time this module was written. Rather than
    hard-importing a ``Circuit`` class that may not match the eventual
    implementation, :meth:`QuantumSimulator.load_circuit` works with
    *any* object that exposes a reasonable circuit-like surface (see
    ``_extract_operations`` / ``_normalize_operation`` below), so this
    module keeps working once ``circuit.py`` is filled in, as long as
    it exposes one of the conventional shapes documented there.
"""
from __future__ import annotations

import logging
import time
from collections import Counter
from dataclasses import dataclass, field
from numbers import Real
from typing import (
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np

from simulator.gates import Gate, get_gate
from simulator.statevector import StateVector
from simulator.utils import probability_distribution
from simulator.Visualization.histogram import Histogram
from simulator.Visualization.statevectorplot import StateVectorPlot

# ---------------------------------------------------------------------------
# Optional integration with validator.py.
#
# validator.py is part of the project structure but, like circuit.py,
# was not available when this module was written. The import is
# therefore best-effort: if a ``validate_circuit`` function is found it
# is used as an additional, authoritative structural check; otherwise
# ``QuantumSimulator`` relies solely on its own internal validation in
# ``_validate_operations``. This mirrors the defensive-import pattern
# already used in ``gates.py`` for ``utils.py``.
# ---------------------------------------------------------------------------
try:
    from simulator.validator import validate_circuit as _external_validate_circuit
except ImportError:  # pragma: no cover - validator.py not yet implemented
    try:
        from validator import validate_circuit as _external_validate_circuit  # type: ignore
    except ImportError:
        _external_validate_circuit = None


logger = logging.getLogger(__name__)


__all__ = [
    "QuantumSimulator",
    "SimulatorError",
    "CircuitNotLoadedError",
    "InvalidCircuitError",
    "UnsupportedGateError",
    "InvalidQubitError",
    "SimulationError",
    "HistoryEntry",
    "CircuitAnalysis",
]


# ==========================================================================
# Type aliases
# ==========================================================================
# A raw, not-yet-normalized operation as it might appear on a circuit
# object: either a mapping (``{"gate": ..., "targets": ...}``), an
# object with equivalent attributes, or a short positional sequence
# (``(gate, targets)`` / ``(gate, targets, controls)``). The exact
# shape is intentionally open-ended because ``circuit.py`` does not yet
# exist -- see the module docstring.
RawOperation = Union[Mapping[str, object], Sequence[object], object]

#: A gate reference as it may appear on a raw operation: either an
#: already-built :class:`~simulator.gates.Gate` or a lookup name.
GateReference = Union[Gate, str]

#: A qubit index sequence as it may appear on a raw operation, before
#: being normalized into a ``Tuple[int, ...]``.
QubitIndices = Sequence[int]


# ==========================================================================
# Exceptions
# ==========================================================================
class SimulatorError(Exception):
    """Base class for all errors raised by :class:`QuantumSimulator`."""


class CircuitNotLoadedError(SimulatorError):
    """Raised when an operation requires a circuit but none was loaded."""


class InvalidCircuitError(SimulatorError):
    """Raised when a circuit is empty, malformed, or fails structural validation."""


class UnsupportedGateError(SimulatorError):
    """Raised when a circuit references a gate the simulator cannot resolve."""


class InvalidQubitError(SimulatorError):
    """Raised when a qubit count or qubit index is out of range."""


class SimulationError(SimulatorError):
    """Raised when execution of a circuit operation fails."""


# ==========================================================================
# Internal data structures
# ==========================================================================
_MISSING = object()


def _get_attr(source: object, *names: str, default: object = _MISSING) -> object:
    """Fetch the first present value among several possible representations.

    Supports plain attributes and mapping keys, so callers do not need
    to know in advance whether a circuit/operation is object-based or
    dict-based.

    Args:
        source: The object (attribute-style) or mapping (dict-style) to
            search.
        *names: Candidate attribute/key names to try, in priority order.
        default: Value returned if none of ``names`` are found. If left
            as the internal sentinel, a :class:`KeyError` is raised.

    Returns:
        The first found value.

    Raises:
        KeyError: If none of ``names`` are found and no ``default`` was
            supplied.
    """
    for name in names:
        if isinstance(source, Mapping):
            if name in source:
                return source[name]
        elif hasattr(source, name):
            return getattr(source, name)

    if default is not _MISSING:
        return default
    raise KeyError(
        f"None of the expected attributes/keys {names!r} were found on "
        f"{source!r}."
    )


def _coerce_qubit_tuple(
    values: Iterable[object], *, field_name: str, op_index: int
) -> Tuple[int, ...]:
    """Coerce an iterable of qubit-like values into a tuple of ``int``.

    Args:
        values: The raw values to coerce (e.g. ``[0, 1]`` or ``(np.int64(0),)``).
        field_name: Name of the field being coerced (``"targets"`` or
            ``"controls"``), used only for error messages.
        op_index: Index of the owning operation, used only for error
            messages.

    Returns:
        A tuple of plain Python ``int`` values.

    Raises:
        InvalidCircuitError: If any value cannot be interpreted as an
            integer qubit index.
    """
    result = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise InvalidCircuitError(
                f"Operation {op_index}: '{field_name}' must contain only "
                f"integer qubit indices, got {value!r} "
                f"({type(value).__name__})."
            )
        result.append(int(value))
    return tuple(result)


@dataclass(frozen=True)
class NormalizedOperation:
    """A circuit operation reduced to exactly what the simulator needs.

    Attributes:
        index: Position of this operation within the loaded circuit
            (0-based).
        gate: The resolved :class:`~simulator.gates.Gate` instance.
        targets: Target qubit indices, in the order expected by
            ``gate.matrix``'s "target" axes.
        controls: Control qubit indices (may be empty). By convention
            (matching the matrix builders in ``gates.py``, e.g. CNOT's
            control-then-target ordering) controls precede targets when
            the two are combined into a single ordered qubit list for
            :meth:`StateVector.apply_unitary`.

    Note:
        This dataclass intentionally does **not** carry a ``gate_name``
        or ``theta`` field: once a raw operation has been resolved via
        :func:`simulator.gates.get_gate`, its rotation angle (if any)
        is already baked into ``gate.matrix``, and its canonical
        identifier lives on ``gate.symbol`` / ``gate.name``. Code that
        needs a string identifier for this operation (e.g. for
        external validation or logging) should read ``gate.symbol``,
        not a nonexistent ``gate_name``/``theta`` attribute on this
        class.
    """

    index: int
    gate: Gate
    targets: Tuple[int, ...]
    controls: Tuple[int, ...] = field(default_factory=tuple)

    @property
    def qubits(self) -> Tuple[int, ...]:
        """Full ordered qubit list (controls then targets) for the matrix."""
        return self.controls + self.targets

    @property
    def is_multi_qubit(self) -> bool:
        """Whether this operation acts on more than one qubit."""
        return len(self.qubits) > 1


@dataclass(frozen=True)
class HistoryEntry:
    """A single, immutable record of one executed circuit step.

    Attributes:
        step: 1-based step number (matches the position of this entry
            in :meth:`QuantumSimulator.history`).
        gate: Symbol/name of the gate that was applied.
        targets: Target qubit indices for this operation.
        controls: Control qubit indices for this operation (may be
            empty).
        statevector: A snapshot (independent copy) of the state
            immediately after this operation was applied.
    """

    step: int
    gate: str
    targets: Tuple[int, ...]
    controls: Tuple[int, ...]
    statevector: StateVector

    def to_dict(self) -> Dict[str, object]:
        """Serialize this history entry into a JSON-safe dictionary.

        Returns:
            A dictionary with primitive/JSON-safe values only, suitable
            for sending to the React frontend.
        """
        return {
            "step": self.step,
            "gate": self.gate,
            "targets": list(self.targets),
            "controls": list(self.controls),
            "statevector": self.statevector.to_dict(),
        }


@dataclass(frozen=True)
class CircuitAnalysis:
    """Static, circuit-level metrics computed once when a circuit is loaded.

    Computing these at load time (rather than on every
    :meth:`QuantumSimulator.statistics` call) avoids re-scanning the
    operation list repeatedly, since none of these values change once
    the circuit is loaded.

    Attributes:
        gate_counts: Mapping from gate symbol (e.g. ``"H"``, ``"CX"``)
            to the number of times it appears in the circuit.
        single_qubit_gate_count: Number of operations acting on exactly
            one qubit.
        multi_qubit_gate_count: Number of operations acting on two or
            more qubits.
        depth: Circuit depth (length of the longest qubit-dependency
            chain).
    """

    gate_counts: Mapping[str, int]
    single_qubit_gate_count: int
    multi_qubit_gate_count: int
    depth: int

    @classmethod
    def empty(cls) -> "CircuitAnalysis":
        """Return the analysis for an empty (no circuit loaded) state."""
        return cls(gate_counts={}, single_qubit_gate_count=0, multi_qubit_gate_count=0, depth=0)

    @classmethod
    def from_operations(cls, operations: Sequence[NormalizedOperation]) -> "CircuitAnalysis":
        """Compute circuit-level metrics in a single pass over ``operations``.

        Args:
            operations: The normalized operations making up the circuit.

        Returns:
            The computed :class:`CircuitAnalysis`.
        """
        if not operations:
            return cls.empty()

        gate_counter: Counter[str] = Counter()
        single_qubit_count = 0
        multi_qubit_count = 0
        last_layer_by_qubit: Dict[int, int] = {}
        max_layer = -1

        for op in operations:
            gate_counter[op.gate.symbol] += 1
            if op.is_multi_qubit:
                multi_qubit_count += 1
            else:
                single_qubit_count += 1

            # Standard "critical path" depth: each operation is placed
            # in the earliest layer that is at least one past the
            # latest layer already occupying any of its qubits.
            layer = max((last_layer_by_qubit.get(q, -1) for q in op.qubits), default=-1) + 1
            for q in op.qubits:
                last_layer_by_qubit[q] = layer
            max_layer = max(max_layer, layer)

        return cls(
            gate_counts=dict(gate_counter),
            single_qubit_gate_count=single_qubit_count,
            multi_qubit_gate_count=multi_qubit_count,
            depth=max_layer + 1,
        )


# ==========================================================================
# QuantumSimulator
# ==========================================================================
class QuantumSimulator:
    """Coordinates circuit loading, execution, and result export.

    ``QuantumSimulator`` owns a :class:`~simulator.statevector.StateVector`
    and an (optional) loaded circuit, and provides the single interface
    the frontend / API layer uses to drive a simulation: load a circuit,
    run it (all at once or step by step), and export the resulting
    state, probabilities, and execution history.

    This class performs no gate mathematics itself; it resolves gate
    definitions via ``gates.get_gate`` and applies them via
    ``StateVector.apply_unitary``.

    Attributes:
        num_qubits: Number of qubits this simulator instance operates
            on. Fixed for the lifetime of the instance.
    """

    #: Inclusive bounds on supported qubit counts for this project.
    #: QuantumSim currently supports at most 4 qubits (dense statevector
    #: simulation; see the module docstring).
    MIN_QUBITS: int = 1
    MAX_QUBITS: int = 4

    def __init__(self, num_qubits: int) -> None:
        """Initialize a simulator for a fixed-size qubit register.

        Args:
            num_qubits: Number of qubits to simulate. Must satisfy
                ``1 <= num_qubits <= QuantumSimulator.MAX_QUBITS``.

        Raises:
            InvalidQubitError: If ``num_qubits`` is not an integer in
                the supported range.
        """
        self.num_qubits: int = self._validate_num_qubits(num_qubits)

        self._state: StateVector = StateVector(self.num_qubits)
        self._circuit: Optional[object] = None
        self._operations: List[NormalizedOperation] = []
        self._analysis: CircuitAnalysis = CircuitAnalysis.empty()
        self._history: List[HistoryEntry] = []
        self._cursor: int = 0
        self._execution_time_seconds: float = 0.0

        logger.debug("QuantumSimulator initialized with %d qubit(s).", self.num_qubits)

    # ---------------------------------------------------------------- reset
    def reset(self) -> None:
        """Reset the quantum state to ``|00...0>`` and clear all history.

        The currently loaded circuit (if any) remains loaded, so
        :meth:`run` / :meth:`step` can be called again immediately
        after a reset without needing to call :meth:`load_circuit`
        again.
        """
        self._state = StateVector(self.num_qubits)
        self._history = []
        self._cursor = 0
        self._execution_time_seconds = 0.0
        logger.debug("Simulator reset to |%s>.", "0" * self.num_qubits)

    # ---------------------------------------------------------- load_circuit
    def load_circuit(self, circuit: object) -> None:
        """Load and validate a circuit, preparing the simulator to run it.

        Args:
            circuit: A circuit-like object. Accepted shapes (checked in
                order) are:

                * A plain ``list``/``tuple`` of per-gate operations.
                * An object exposing ``.operations`` / ``.instructions``
                  / ``.gates`` -- an iterable of per-gate operations.

                Each operation itself may be an object with
                ``gate``/``name`` and ``targets``/``qubits`` attributes,
                a mapping with equivalent keys, or a 2-3 element
                ``(gate, targets[, controls])`` sequence. See
                :meth:`_normalize_operation` for the exact rules.

        Raises:
            InvalidCircuitError: If the circuit is empty, malformed, or
                fails validation (structural or qubit-range checks).
            UnsupportedGateError: If any operation references a gate
                name the simulator cannot resolve, or supplies an
                invalid parameter for a parameterized gate.
        """
        raw_operations = self._extract_operations(circuit)
        if not raw_operations:
            raise InvalidCircuitError("Circuit contains no operations.")

        declared_qubits = _get_attr(circuit, "num_qubits", default=None)
        if declared_qubits is not None and declared_qubits != self.num_qubits:
            raise InvalidCircuitError(
                f"Circuit declares {declared_qubits} qubit(s) but this "
                f"simulator was constructed for {self.num_qubits} qubit(s)."
            )

        operations = [
            self._normalize_operation(index, raw_op)
            for index, raw_op in enumerate(raw_operations)
        ]
        self._validate_operations(circuit, operations)

        self._circuit = circuit
        self._operations = operations
        self._analysis = CircuitAnalysis.from_operations(operations)
        self.reset()
        logger.info(
            "Loaded circuit with %d operation(s) for %d qubit(s) "
            "(depth=%d).",
            len(operations),
            self.num_qubits,
            self._analysis.depth,
        )

    # --------------------------------------------------------------- run
    def run(self) -> StateVector:
        """Execute every remaining operation in the loaded circuit.

        Returns:
            The final :class:`StateVector` after all operations have
            been applied.

        Raises:
            CircuitNotLoadedError: If no circuit has been loaded.
            SimulationError: If applying any operation fails.
        """
        self._require_circuit()
        with self._timed_execution():
            while self._cursor < len(self._operations):
                self._execute_next_operation()
        return self.current_state()

    # -------------------------------------------------------------- step
    def step(self) -> StateVector:
        """Execute exactly one operation from the loaded circuit.

        Intended for step-by-step / animated visualization, where the
        frontend re-renders the state after each gate.

        Returns:
            The :class:`StateVector` immediately after the executed
            operation.

        Raises:
            CircuitNotLoadedError: If no circuit has been loaded.
            SimulationError: If the circuit has already been fully
                executed, or if applying the operation fails.
        """
        self._require_circuit()
        with self._timed_execution():
            self._execute_next_operation()
        return self.current_state()

    # ---------------------------------------------------------- run_until
    def run_until(self, step_number: int) -> StateVector:
        """Execute operations ``0`` through ``step_number`` (inclusive).

        If the simulator has already progressed past ``step_number``,
        it is transparently reset and re-run from the beginning, since
        gate application is not generally invertible.

        Args:
            step_number: The step to execute up to and including.
                ``0`` returns the initial ``|00...0>`` state without
                executing anything; the maximum valid value is the
                total number of operations in the circuit.

        Returns:
            The :class:`StateVector` after ``step_number`` operations
            have been applied.

        Raises:
            CircuitNotLoadedError: If no circuit has been loaded.
            InvalidCircuitError: If ``step_number`` is out of range for
                the loaded circuit.
            SimulationError: If applying any operation fails.
        """
        self._require_circuit()
        total_steps = len(self._operations)
        if not isinstance(step_number, int) or not (0 <= step_number <= total_steps):
            raise InvalidCircuitError(
                f"step_number must be an int in [0, {total_steps}], "
                f"got {step_number!r}."
            )

        if step_number < self._cursor:
            self.reset()

        with self._timed_execution():
            while self._cursor < step_number:
                self._execute_next_operation()
        return self.current_state()

    # ----------------------------------------------------- current_state
    def current_state(self) -> StateVector:
        """Return the simulator's current quantum state.

        Returns:
            An independent copy of the current :class:`StateVector`.
        """
        return self._state.copy()

    # ---------------------------------------------------------- history
    def history(self) -> List[Dict[str, object]]:
        """Return the complete execution history so far.

        Returns:
            A list of JSON-safe dictionaries, one per executed step,
            each containing ``step``, ``gate``, ``targets``,
            ``controls``, and ``statevector``.
        """
        return [entry.to_dict() for entry in self._history]

    # ------------------------------------------------------ probabilities
    def probabilities(self) -> Dict[str, float]:
        """Return the measurement probability distribution of the current state.

        Reuses :func:`simulator.utils.probability_distribution` so the
        Born-rule computation lives in exactly one place.

        Returns:
            An ordered mapping from ket labels (e.g. ``"|01>"``) to
            probabilities.
        """
        return dict(probability_distribution(self._state.amplitudes))

    # -------------------------------------------------------- bloch_data
    def bloch_data(self, qubit: int) -> Dict[str, float]:
        """Return Bloch sphere coordinates for a single qubit's reduced state.

        Reuses :meth:`StateVector.reduced_density_matrix` rather than
        re-deriving the partial trace here.

        Args:
            qubit: Index of the qubit to project onto the Bloch sphere.

        Returns:
            A dictionary with keys ``"x"``, ``"y"``, ``"z"``, ``"length"``,
            ``"blochVectorLength"``, ``"purity"``, ``"reduced_purity"``,
            ``"theta"``, and ``"phi"``.

        Raises:
            InvalidQubitError: If ``qubit`` is out of range.
        """
        self._validate_qubit_index(qubit)

        rho = self._state.reduced_density_matrix(qubit)
        x = float(2.0 * rho[0, 1].real)
        y = float(-2.0 * rho[0, 1].imag)
        z = float((rho[0, 0] - rho[1, 1]).real)

        if abs(x) < 1e-10:
            x = 0.0
        if abs(y) < 1e-10:
            y = 0.0
        if abs(z) < 1e-10:
            z = 0.0

        length = float(np.sqrt(x * x + y * y + z * z))
        if abs(length) < 1e-10:
            length = 0.0

        reduced_purity = float(np.real(np.trace(rho @ rho)))

        if length < 1e-10:
            theta = None
            phi = None
            has_valid_direction = False
        else:
            theta = float(np.arccos(np.clip(z / length, -1.0, 1.0)))
            phi = float(np.arctan2(y, x) % (2.0 * np.pi))
            has_valid_direction = True

        return {
            "x": x,
            "y": y,
            "z": z,
            "length": length,
            "blochVectorLength": length,
            "purity": reduced_purity,
            "reduced_purity": reduced_purity,
            "theta": theta,
            "phi": phi,
            "has_valid_direction": has_valid_direction,
        }

    # ------------------------------------------------------- state_plot
    def state_plot(self, *, precision: int = 6) -> StateVectorPlot:
        """Return a display-ready amplitude plot of the current state.

        Reuses :meth:`~simulator.Visualization.statevectorplot.
        StateVectorPlot.from_statevector` rather than re-deriving the
        real/imaginary/magnitude/phase decomposition here, mirroring
        how :meth:`bloch_data` reuses
        :meth:`StateVector.reduced_density_matrix`.

        Args:
            precision: Default number of decimal places used when
                rounding values for display on the returned
                :class:`~simulator.Visualization.statevectorplot.StateVectorPlot`.

        Returns:
            A :class:`~simulator.Visualization.statevectorplot.StateVectorPlot`
            built from an independent copy of the current state.
        """
        return StateVectorPlot.from_statevector(self._state, precision=precision)

    # -------------------------------------------------------- histogram
    def histogram(self, *, precision: int = 6) -> Histogram:
        """Return a display-ready probability histogram of the current state.

        Reuses :meth:`~simulator.Visualization.histogram.Histogram.
        from_statevector` rather than re-deriving the Born-rule
        probability distribution here.

        Args:
            precision: Default number of decimal places used when
                rounding probabilities for display on the returned
                :class:`~simulator.Visualization.histogram.Histogram`.

        Returns:
            A :class:`~simulator.Visualization.histogram.Histogram`
            built from an independent copy of the current state.
        """
        return Histogram.from_statevector(self._state, precision=precision)

    # ------------------------------------------------------- statevector
    def statevector(self) -> StateVector:
        """Return an independent copy of the current statevector object.

        Returns:
            A :class:`StateVector` copy (use :meth:`amplitudes` if a
            raw NumPy array of complex amplitudes is preferred).
        """
        return self._state.copy()

    # -------------------------------------------------------- amplitudes
    def amplitudes(self) -> np.ndarray:
        """Return the raw complex amplitudes of the current state.

        Returns:
            A NumPy array of shape ``(2 ** num_qubits,)``.
        """
        return self._state.amplitudes

    # -------------------------------------------------------- statistics
    def statistics(self) -> Dict[str, object]:
        """Return summary statistics about the loaded circuit and its run.

        Returns:
            A dictionary containing comprehensive circuit and run statistics.
        """
        usage = [0] * self.num_qubits
        for op in self._operations:
            for q in op.qubits:
                usage[q] += 1

        active_indices = [q for q, count in enumerate(usage) if count > 0]
        active_count = len(active_indices)
        unused_count = self.num_qubits - active_count
        utilization = (active_count / self.num_qubits) * 100.0 if self.num_qubits > 0 else 0.0
        total_gates = len(self._operations)
        single_gates = self._analysis.single_qubit_gate_count
        multi_gates = self._analysis.multi_qubit_gate_count
        depth = self._analysis.depth

        probs = self.probabilities()
        dominant_ket = max(probs, key=probs.get) if probs else ("|" + "0" * self.num_qubits + ">")
        dominant_state = dominant_ket.replace("|", "").replace(">", "")

        return {
            "num_qubits": self.num_qubits,
            "numQubits": self.num_qubits,
            "qubits": self.num_qubits,
            "total_gates": total_gates,
            "totalGates": total_gates,
            "num_gates": total_gates,
            "gates_executed": total_gates,
            "single_qubit_gates": single_gates,
            "single_qubit_gate_count": single_gates,
            "singleQubitGates": single_gates,
            "multi_qubit_gates": multi_gates,
            "multi_qubit_gate_count": multi_gates,
            "multiQubitGates": multi_gates,
            "active_qubits": active_count,
            "activeQubits": active_count,
            "active_qubit_indices": active_indices,
            "unused_qubits": unused_count,
            "qubit_utilization": utilization,
            "qubitUtilization": utilization,
            "utilization_percentage": utilization,
            "circuit_depth": depth,
            "circuitDepth": depth,
            "execution_time_seconds": self._execution_time_seconds,
            "memory_usage_bytes": self._approximate_memory_usage(),
            "steps_executed": self._cursor,
            "purity": 1.0,
            "global_purity": 1.0,
            "dominant_state": dominant_state,
            "gate_counts": dict(self._analysis.gate_counts),
        }

    # ------------------------------------------------------------ summary
    def summary(self) -> str:
        """Return a human-readable text summary of the current simulation.

        Returns:
            A multi-section formatted string covering the circuit,
            statistics, final state, and probability distribution.
        """
        sections = [
            self._format_circuit_section(),
            self._format_statistics_section(),
            self._format_final_state_section(),
            self._format_probability_section(),
        ]
        return "\n\n".join(sections)

    # -------------------------------------------------------- compute_unitary
    def compute_unitary(self) -> Dict[str, Any]:
        """Compute the exact 2^n x 2^n Unitary Transformation Matrix U of the loaded circuit.

        Evolves standard basis vectors |j> through all circuit operations using
        the simulator's core engine, guaranteeing identical qubit-ordering
        and matrix-composition conventions as statevector evolution.

        Returns:
            A dictionary containing:
            * ``num_qubits`` / ``dim_size`` / ``dimension``
            * ``basis_states`` -- list of ket strings (e.g. '|00⟩')
            * ``unitary_matrix`` / ``unitaryMatrix`` -- 2D list of formatted strings
            * ``raw_matrix`` -- 2D list of dicts with {"re": float, "im": float}
            * ``is_unitary`` -- boolean indicating U^dagger U ≈ I within tolerance
        """
        num_qubits = self.num_qubits
        dim = 1 << num_qubits

        matrix_columns = []
        for j in range(dim):
            sv = StateVector(num_qubits)
            amps = np.zeros(dim, dtype=complex)
            amps[j] = 1.0 + 0.0j
            sv._amplitudes = amps

            for op in self._operations:
                if op.gate.symbol in ("M", "MEASURE") or op.gate.name.upper() in ("MEASURE", "MEASUREMENT", "M"):
                    continue
                sv.apply_unitary(op.gate.matrix, target_qubits=op.qubits, validate=False)

            matrix_columns.append(sv.amplitudes)

        if matrix_columns:
            U = np.column_stack(matrix_columns)
        else:
            U = np.eye(dim, dtype=complex)

        identity = np.eye(dim, dtype=complex)
        udagger_u = U.conj().T @ U
        is_unitary_valid = bool(np.allclose(udagger_u, identity, atol=1e-8))

        basis_states = [f"|{bin(i)[2:].zfill(num_qubits)}⟩" for i in range(dim)]

        formatted_matrix = []
        raw_matrix = []

        for i in range(dim):
            row_fmt = []
            row_raw = []
            for j in range(dim):
                val = U[i, j]
                re = float(val.real)
                im = float(val.imag)
                if abs(re) < 1e-10: re = 0.0
                if abs(im) < 1e-10: im = 0.0

                if im == 0:
                    if re == 0: fmt_str = "0"
                    elif re == 1: fmt_str = "1"
                    elif re == -1: fmt_str = "-1"
                    else: fmt_str = f"{re:.4f}"
                elif re == 0:
                    if im == 1: fmt_str = "i"
                    elif im == -1: fmt_str = "-i"
                    else: fmt_str = f"{im:.4f}i"
                else:
                    sign = " + " if im > 0 else " - "
                    abs_im = abs(im)
                    im_str = "i" if abs_im == 1 else f"{abs_im:.4f}i"
                    fmt_str = f"{re:.4f}{sign}{im_str}"

                row_fmt.append(fmt_str)
                row_raw.append({"re": re, "im": im})

            formatted_matrix.append(row_fmt)
            raw_matrix.append(row_raw)

        return {
            "num_qubits": num_qubits,
            "dimension": f"{dim} × {dim}",
            "dim_size": dim,
            "basis_states": basis_states,
            "unitary_matrix": formatted_matrix,
            "unitaryMatrix": formatted_matrix,
            "raw_matrix": raw_matrix,
            "is_unitary": is_unitary_valid,
        }

    # -------------------------------------------------------- export_results
    def export_results(self) -> Dict[str, object]:
        """Package the full simulation state for the frontend.

        Returns:
            A JSON-safe dictionary with keys ``statevector``,
            ``amplitudes``, ``probabilities``, ``statistics``,
            ``history``, ``circuit_summary``, and ``unitary_matrix``.
        """
        state_dict = self._state.to_dict()
        stats = self.statistics()
        probs = self.probabilities()
        unitary_dict = self.compute_unitary()

        circuit_summary_dict = {
            "num_qubits": self.num_qubits,
            "total_gates": stats["total_gates"],
            "single_qubit_gates": stats["single_qubit_gates"],
            "multi_qubit_gates": stats["multi_qubit_gates"],
            "active_qubits": stats["active_qubits"],
            "qubit_utilization": stats["qubit_utilization"],
            "circuit_depth": stats["circuit_depth"],
            "global_purity": 1.0,
            "dominant_state": stats["dominant_state"],
            "text": self.summary(),
        }

        return {
            "statevector": state_dict,
            "amplitudes": state_dict["amplitudes"],
            "probabilities": probs,
            "statistics": stats,
            "history": self.history(),
            "circuit_summary": circuit_summary_dict,
            "unitary_matrix": unitary_dict,
            "unitaryMatrix": unitary_dict,
        }

    # ======================================================================
    # Internal helpers -- execution
    # ======================================================================
    def _require_circuit(self) -> None:
        """Raise :class:`CircuitNotLoadedError` if no circuit is loaded."""
        if self._circuit is None:
            raise CircuitNotLoadedError(
                "No circuit has been loaded. Call load_circuit() first."
            )

    def _timed_execution(self) -> "_ExecutionTimer":
        """Return a context manager that accumulates wall-clock execution time.

        Centralizes the "measure elapsed time and add it to
        ``_execution_time_seconds``" pattern shared by :meth:`run`,
        :meth:`step`, and :meth:`run_until`.

        Returns:
            A context manager suitable for use in a ``with`` statement.
        """
        return _ExecutionTimer(self)

    def _execute_next_operation(self) -> None:
        """Apply the next pending operation and append a history entry.

        Raises:
            SimulationError: If there are no remaining operations, or
                if applying the operation fails.
        """
        if self._cursor >= len(self._operations):
            raise SimulationError(
                "No remaining operations to execute; the circuit has "
                "already been fully run. Call reset() to run it again."
            )

        operation = self._operations[self._cursor]
        self._apply_operation(operation)
        self._cursor += 1
        self._history.append(
            HistoryEntry(
                step=self._cursor,
                gate=operation.gate.symbol,
                targets=operation.targets,
                controls=operation.controls,
                statevector=self._state.copy(),
            )
        )

    def _apply_operation(self, operation: NormalizedOperation) -> None:
        """Apply a single normalized operation to the current state.

        This is the one seam that should be swapped over to delegate to
        ``gate_engine.py`` once that module exists (e.g. calling
        something like ``gate_engine.apply(self._state, operation)``
        instead of calling ``StateVector.apply_unitary`` directly).
        Until then it applies the gate's matrix directly using the
        primitives already available in ``gates.py`` /
        ``statevector.py``.

        Args:
            operation: The normalized operation to apply.

        Raises:
            SimulationError: If applying the gate's matrix fails.
        """
        try:
            if operation.gate.symbol in ("M", "MEASURE") or operation.gate.name.upper() in ("MEASURE", "MEASUREMENT", "M"):
                from simulator.measurement import measure_qubit
                for target in operation.targets:
                    measure_qubit(self._state, target)
            else:
                self._state.apply_unitary(operation.gate.matrix, operation.qubits)
        except Exception as exc:  # noqa: BLE001 - re-raised with context below
            raise SimulationError(
                f"Failed to apply gate '{operation.gate.symbol}' at step "
                f"{self._cursor + 1} (qubits={list(operation.qubits)}): {exc}"
            ) from exc

    # ======================================================================
    # Internal helpers -- statistics / summary
    # ======================================================================
    def _approximate_memory_usage(self) -> int:
        """Approximate current memory usage in bytes.

        Accounts for the live statevector plus every snapshot retained
        in the execution history (each history entry owns an
        independent copy of the state at that step).

        Returns:
            Approximate memory usage in bytes.
        """
        per_state_bytes = self._state.amplitudes.nbytes
        return per_state_bytes * (1 + len(self._history))

    def _format_circuit_section(self) -> str:
        """Render the "Circuit" section of :meth:`summary`."""
        lines = ["=== Circuit ==="]
        if not self._operations:
            lines.append("  No circuit loaded.")
            return "\n".join(lines)

        for op in self._operations:
            control_suffix = f", controls={list(op.controls)}" if op.controls else ""
            lines.append(
                f"  [{op.index + 1:>2}] {op.gate.symbol:<5} "
                f"targets={list(op.targets)}{control_suffix}"
            )
        return "\n".join(lines)

    def _format_statistics_section(self) -> str:
        """Render the "Statistics" section of :meth:`summary`."""
        lines = ["=== Statistics ==="]
        for key, value in self.statistics().items():
            lines.append(f"  {key}: {value}")
        return "\n".join(lines)

    def _format_final_state_section(self) -> str:
        """Render the "Final State" section of :meth:`summary`."""
        return f"=== Final State ===\n  {self._state.to_ket_notation()}"

    def _format_probability_section(self) -> str:
        """Render the "Probability Summary" section of :meth:`summary`."""
        lines = ["=== Probability Summary ==="]
        nonzero = [
            (label, probability)
            for label, probability in self.probabilities().items()
            if probability > 0
        ]
        if not nonzero:
            lines.append("  (no measurable outcomes)")
        for label, probability in nonzero:
            lines.append(f"  {label}: {probability:.4%}")
        return "\n".join(lines)

    # ======================================================================
    # Internal helpers -- construction-time validation
    # ======================================================================
    @classmethod
    def _validate_num_qubits(cls, num_qubits: int) -> int:
        """Validate the qubit count supplied to the constructor.

        Args:
            num_qubits: The requested qubit count.

        Returns:
            ``num_qubits``, unchanged, if valid.

        Raises:
            InvalidQubitError: If ``num_qubits`` is not an integer in
                ``[MIN_QUBITS, MAX_QUBITS]``.
        """
        if not isinstance(num_qubits, int) or isinstance(num_qubits, bool):
            raise InvalidQubitError(
                f"num_qubits must be an int, got {type(num_qubits).__name__}."
            )
        if not (cls.MIN_QUBITS <= num_qubits <= cls.MAX_QUBITS):
            raise InvalidQubitError(
                f"num_qubits must be between {cls.MIN_QUBITS} and "
                f"{cls.MAX_QUBITS} (QuantumSim currently supports at most "
                f"{cls.MAX_QUBITS} qubits), got {num_qubits}."
            )
        return num_qubits

    def _validate_qubit_index(self, qubit: int) -> None:
        """Validate a single qubit index against this simulator's register size.

        Args:
            qubit: The qubit index to validate.

        Raises:
            InvalidQubitError: If ``qubit`` is not an integer in
                ``[0, num_qubits)``.
        """
        if isinstance(qubit, bool) or not isinstance(qubit, int):
            raise InvalidQubitError(
                f"qubit must be an int, got {type(qubit).__name__}."
            )
        if not (0 <= qubit < self.num_qubits):
            raise InvalidQubitError(
                f"qubit index {qubit} is out of range for a "
                f"{self.num_qubits}-qubit register (valid range: 0 to "
                f"{self.num_qubits - 1})."
            )

    # ======================================================================
    # Internal helpers -- circuit normalization
    # ======================================================================
    @staticmethod
    def _extract_operations(circuit: object) -> List[RawOperation]:
        """Pull a flat list of raw operations out of a circuit-like object.

        Args:
            circuit: The circuit object passed to :meth:`load_circuit`.

        Returns:
            A list of raw (not yet normalized) operations.

        Raises:
            InvalidCircuitError: If no recognizable operation sequence
                can be found on ``circuit``.
        """
        if isinstance(circuit, (list, tuple)):
            return list(circuit)

        for attribute_name in ("operations", "instructions", "gates"):
            value = _get_attr(circuit, attribute_name, default=None)
            if value is not None:
                return list(value)

        raise InvalidCircuitError(
            "Could not find an operation sequence on the given circuit "
            "object. Expected a list/tuple of operations, or an object "
            "exposing an 'operations', 'instructions', or 'gates' "
            "attribute."
        )

    @classmethod
    def _normalize_operation(cls, index: int, raw_op: RawOperation) -> NormalizedOperation:
        """Convert a single raw circuit operation into a NormalizedOperation.

        Accepts, in order of preference:

        1. An object/mapping with a ``gate``/``name`` field and a
           ``targets``/``target_qubits``/``qubits`` field, plus optional
           ``controls``/``control_qubits`` and ``params``/``parameters``
           (searched for a ``"theta"`` entry) fields.
        2. A ``(gate, targets)`` or ``(gate, targets, controls)`` tuple
           or list.

        The ``gate`` field may be either a ready-made
        :class:`~simulator.gates.Gate` instance or a gate name string
        resolvable via :func:`simulator.gates.get_gate`.

        Args:
            index: Position of this operation in the circuit (used for
                error messages).
            raw_op: The raw operation to normalize.

        Returns:
            The normalized operation.

        Raises:
            InvalidCircuitError: If the operation's shape or qubit
                indices cannot be interpreted.
            UnsupportedGateError: If the referenced gate cannot be
                resolved.
        """
        gate_ref, targets, controls, params = cls._unpack_raw_operation(index, raw_op)

        gate = cls._resolve_gate(index, gate_ref, params)
        targets_tuple = _coerce_qubit_tuple(targets, field_name="targets", op_index=index)
        controls_tuple = _coerce_qubit_tuple(controls or (), field_name="controls", op_index=index)

        return NormalizedOperation(
            index=index, gate=gate, targets=targets_tuple, controls=controls_tuple
        )

    @staticmethod
    def _unpack_raw_operation(
        index: int, raw_op: RawOperation
    ) -> Tuple[GateReference, QubitIndices, QubitIndices, Mapping[str, object]]:
        """Extract ``(gate, targets, controls, params)`` from a raw operation.

        Args:
            index: Position of this operation in the circuit (used for
                error messages).
            raw_op: The raw operation to unpack.

        Returns:
            A ``(gate_ref, targets, controls, params)`` tuple. ``controls``
            defaults to ``()`` and ``params`` defaults to ``{}`` when not
            supplied.

        Raises:
            InvalidCircuitError: If ``raw_op`` does not match any
                recognized shape.
        """
        if isinstance(raw_op, (tuple, list)):
            if len(raw_op) == 2:
                gate_ref, targets = raw_op
                return gate_ref, targets, (), {}
            if len(raw_op) == 3:
                gate_ref, targets, controls = raw_op
                return gate_ref, targets, controls, {}
            raise InvalidCircuitError(
                f"Operation {index} is a sequence of length {len(raw_op)}; "
                f"expected (gate, targets) or (gate, targets, controls)."
            )

        try:
            gate_ref = _get_attr(raw_op, "gate_name", "gate", "name")
            targets = _get_attr(raw_op, "targets", "target_qubits", "qubits")
        except KeyError as exc:
            raise InvalidCircuitError(
                f"Operation {index} ({raw_op!r}) is missing a resolvable "
                f"gate and/or target-qubit field."
            ) from exc

        controls = _get_attr(raw_op, "controls", "control_qubits", default=())
        params = dict(_get_attr(raw_op, "params", "parameters", default={}) or {})
        theta_val = _get_attr(raw_op, "theta", default=None)
        if theta_val is not None and "theta" not in params:
            params["theta"] = theta_val
        return gate_ref, targets, controls, params

    @staticmethod
    def _resolve_gate(index: int, gate_ref: GateReference, params: Mapping[str, object]) -> Gate:
        """Resolve a gate reference (Gate instance or name) into a Gate.

        Args:
            index: Position of the owning operation (for error context).
            gate_ref: Either a :class:`Gate` instance or a gate name
                string.
            params: Optional parameter mapping; a ``"theta"`` entry is
                used for parameterized gates (RX, RY, RZ, PHASE) when
                ``gate_ref`` is a name rather than a ready-made
                ``Gate``.

        Returns:
            The resolved :class:`Gate`.

        Raises:
            UnsupportedGateError: If ``gate_ref`` cannot be resolved, or
                if a parameterized gate is given a non-numeric or
                non-finite ``theta``.
        """
        if isinstance(gate_ref, Gate):
            return gate_ref

        if not isinstance(gate_ref, str):
            raise UnsupportedGateError(
                f"Operation {index} has a gate reference of unsupported "
                f"type {type(gate_ref).__name__}; expected a Gate "
                f"instance or a gate name string."
            )

        theta = params.get("theta") if isinstance(params, Mapping) else None
        if theta is not None:
            if isinstance(theta, bool) or not isinstance(theta, Real):
                raise UnsupportedGateError(
                    f"Operation {index}: theta must be a real number, got "
                    f"{theta!r} ({type(theta).__name__})."
                )
            if not np.isfinite(float(theta)):
                raise UnsupportedGateError(
                    f"Operation {index}: theta must be finite, got {theta!r}."
                )

        try:
            return get_gate(gate_ref, theta=theta)
        except ValueError as exc:
            raise UnsupportedGateError(
                f"Operation {index} references unsupported gate "
                f"'{gate_ref}': {exc}"
            ) from exc

    # ======================================================================
    # Internal helpers -- circuit validation
    # ======================================================================
    def _validate_operations(
        self, circuit: object, operations: Sequence[NormalizedOperation]
    ) -> None:
        """Validate a normalized circuit before it is loaded.

        Prefers the project's external ``validator.py`` (if available)
        as an additional, authoritative structural check, applied to
        the already-*normalized* operations. Always also performs the
        simulator's own qubit-range/duplicate checks locally, since
        those are cheap, self-contained, and do not depend on
        ``validator.py`` existing yet.

        Note:
            ``NormalizedOperation`` stores a resolved
            :class:`~simulator.gates.Gate` instance on its ``gate``
            field -- it has no ``gate_name`` or ``theta`` attribute of
            its own (any rotation angle is already baked into
            ``gate.matrix`` by the time an operation reaches this
            point). The gate's string identifier for external
            validation is therefore read off ``op.gate.symbol``, and
            ``theta`` is passed through as ``None`` since it is no
            longer available (and not needed for the arity/qubit-range
            checks ``validate_circuit`` performs).

        Args:
            circuit: The original circuit object passed to
                :meth:`load_circuit`.
            operations: The already-normalized operations.

        Raises:
            InvalidCircuitError: If validation fails.
        """
        if _external_validate_circuit is not None:
            try:
                operation_tuples = [
                    (
                        op.gate.symbol,
                        list(op.targets),
                        list(op.controls),
                        None,
                    )
                    for op in operations
                ]
                result = _external_validate_circuit(
                    operation_tuples,
                    self.num_qubits,
                )
            except Exception as exc:  # noqa: BLE001
                raise InvalidCircuitError(
                    f"Circuit failed external validation: {exc}"
                ) from exc
            if result is False:
                raise InvalidCircuitError(
                    "Circuit failed external validation (validate_circuit "
                    "returned False)."
                )

        for op in operations:
            self._validate_single_operation(op)

    def _validate_single_operation(self, op: NormalizedOperation) -> None:
        """Run all structural checks for a single normalized operation.

        Checks, in order:

        1. At least one target qubit is specified.
        2. No duplicate qubits within ``targets``.
        3. No duplicate qubits within ``controls``.
        4. No qubit appears in both ``targets`` and ``controls``.
        5. Every qubit index is within ``[0, num_qubits)``.
        6. The gate's matrix dimension matches the number of qubits it
           is applied to.

        Args:
            op: The normalized operation to validate.

        Raises:
            InvalidCircuitError: If any check fails.
        """
        if not op.targets:
            raise InvalidCircuitError(
                f"Operation {op.index} specifies no target qubits."
            )

        self._require_no_duplicates(op.targets, field_name="targets", op_index=op.index)
        self._require_no_duplicates(op.controls, field_name="controls", op_index=op.index)

        overlap = set(op.targets) & set(op.controls)
        if overlap:
            raise InvalidCircuitError(
                f"Operation {op.index} uses qubit(s) {sorted(overlap)} as "
                f"both a control and a target; a qubit cannot be both at "
                f"once."
            )

        for qubit in op.qubits:
            if not (0 <= qubit < self.num_qubits):
                raise InvalidCircuitError(
                    f"Operation {op.index} references qubit {qubit}, which "
                    f"is out of range for a {self.num_qubits}-qubit "
                    f"register (valid range: 0 to {self.num_qubits - 1})."
                )

        expected_dim = 2 ** len(op.qubits)
        if op.gate.dimension != expected_dim:
            raise InvalidCircuitError(
                f"Operation {op.index} applies gate '{op.gate.symbol}' "
                f"({op.gate.dimension}x{op.gate.dimension}) to "
                f"{len(op.qubits)} qubit(s) (expected a "
                f"{expected_dim}x{expected_dim} matrix). Controlled "
                f"variants of gates not already present in "
                f"gates.GATE_REGISTRY (e.g. a controlled-RX) are not yet "
                f"supported by this simulator and will require the "
                f"future gate_engine.py module to expand them."
            )

    @staticmethod
    def _require_no_duplicates(qubits: Tuple[int, ...], *, field_name: str, op_index: int) -> None:
        """Raise if ``qubits`` contains any repeated qubit index.

        Args:
            qubits: The qubit indices to check.
            field_name: ``"targets"`` or ``"controls"``, used only for
                the error message.
            op_index: Index of the owning operation, used only for the
                error message.

        Raises:
            InvalidCircuitError: If a duplicate is found.
        """
        seen = set()
        for qubit in qubits:
            if qubit in seen:
                raise InvalidCircuitError(
                    f"Operation {op_index}: duplicate qubit {qubit} in "
                    f"'{field_name}' {list(qubits)}."
                )
            seen.add(qubit)

    def __repr__(self) -> str:
        return (
            f"QuantumSimulator(num_qubits={self.num_qubits}, "
            f"circuit_loaded={self._circuit is not None}, "
            f"steps_executed={self._cursor}/{len(self._operations)})"
        )


class _ExecutionTimer:
    """Context manager that accumulates elapsed time onto a simulator.

    Not part of the public API; used internally by
    :meth:`QuantumSimulator._timed_execution` to avoid repeating the
    "start a perf_counter, add the delta in a finally block" pattern
    across :meth:`run`, :meth:`step`, and :meth:`run_until`.
    """

    __slots__ = ("_simulator", "_start")

    def __init__(self, simulator: QuantumSimulator) -> None:
        self._simulator = simulator
        self._start = 0.0

    def __enter__(self) -> "_ExecutionTimer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        elapsed = time.perf_counter() - self._start
        self._simulator._execution_time_seconds += elapsed  # noqa: SLF001
