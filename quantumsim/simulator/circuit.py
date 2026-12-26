"""circuit.py

Circuit builder for QuantumSim.

This module defines the :class:`Circuit` and :class:`CircuitOperation`
data structures used to *describe* a quantum circuit: which gates are
applied, to which qubits, in which order, and with which parameters.

Division of responsibility (see also the module docstrings of
``gates.py`` and ``gate_engine.py``):

    * ``gates.py``        -- gate *definitions* (matrices + metadata).
    * ``gate_engine.py``  -- gate *execution* against a ``StateVector``.
    * ``circuit.py``      -- (this module) a stateless, serializable
                              *description* of a sequence of gate
                              applications. It never touches a
                              ``StateVector`` and never imports
                              ``gate_engine``.

A :class:`Circuit` is intentionally "dumb": it validates that the
operations it is asked to store are internally consistent (qubit
indices in range, no duplicate/overlapping targets and controls,
required parameters present, recognized gate names) but it never
simulates anything. Simulation is the job of ``gate_engine.py``, which
can consume ``circuit.operations`` (an ordered tuple of
:class:`CircuitOperation`) without any changes to either module.

Typical usage example:

    from simulator.circuit import Circuit

    circuit = Circuit(2)
    circuit.h(0)
    circuit.cnot(0, 1)

    print(circuit.summary())
    print(circuit.export_python())

    payload = circuit.to_json()
    restored = Circuit.from_json(payload)
    assert restored == circuit
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Iterator

from simulator.gates import get_gate

__all__ = [
    "Circuit",
    "CircuitOperation",
    "CircuitError",
    "InvalidGateError",
    "InvalidQubitError",
    "DuplicateQubitError",
    "MissingParameterError",
]

logger = logging.getLogger(__name__)

#: QuantumSim's simulator currently only supports 1-4 qubit registers.
MIN_QUBITS: int = 1
MAX_QUBITS: int = 4

#: Canonical gate names (after alias resolution via ``gates.get_gate``)
#: that require a ``theta`` parameter.
_PARAMETERIZED_GATES: frozenset[str] = frozenset({"RX", "RY", "RZ", "PHASE"})


# ==========================================================================
# Exceptions
# ==========================================================================
class CircuitError(Exception):
    """Base class for all errors raised by :mod:`circuit`."""


class InvalidGateError(CircuitError):
    """Raised when a gate name is not recognized by ``gates.get_gate``."""


class InvalidQubitError(CircuitError):
    """Raised when a qubit index is out of range, negative, or the
    number of qubits supplied does not match what a gate expects.
    """


class DuplicateQubitError(CircuitError):
    """Raised when a qubit index is reused across targets/controls in a
    way that would make a gate application ambiguous (duplicate
    targets, duplicate controls, or a target/control overlap).
    """


class MissingParameterError(CircuitError):
    """Raised when a parameterized gate (e.g. ``RX``) is added without
    the required ``theta`` angle, or a non-parameterized gate is given
    a ``theta`` it does not accept.
    """


# ==========================================================================
# CircuitOperation
# ==========================================================================
@dataclass(frozen=True)
class CircuitOperation:
    """A single, immutable gate application recorded on a `Circuit`.

    Attributes:
        gate_name: Canonical or alias name of the gate, e.g. ``"H"``,
            ``"CNOT"``, ``"RX"``. Resolved via
            :func:`simulator.gates.get_gate`.
        targets: Target qubit indices the gate acts on directly (i.e.
            every qubit index except the controls), in the order
            required by the gate's matrix convention.
        controls: Control qubit indices that gate the operation (empty
            for uncontrolled gates such as ``H`` or ``SWAP``).
        theta: Rotation/phase angle in radians for parameterized gates
            (``RX``, ``RY``, ``RZ``, ``PHASE``); ``None`` otherwise.
        step: Zero-based position of this operation within the
            circuit's operation list at the time it was added.

    Raises:
        InvalidQubitError: If ``targets`` is empty or contains
            negative indices.
        DuplicateQubitError: If ``targets`` or ``controls`` contain
            duplicates, or if a qubit appears in both.
        MissingParameterError: If ``theta`` is ``None`` for a
            parameterized gate, or is supplied for a
            non-parameterized gate.
    """

    gate_name: str
    targets: tuple[int, ...]
    controls: tuple[int, ...]
    theta: float | None
    step: int

    def __post_init__(self) -> None:
        """Validates this operation's internal consistency.

        Raises:
            InvalidQubitError: If ``targets`` is empty, or any target
                or control index is negative.
            DuplicateQubitError: If duplicate targets, duplicate
                controls, or a target/control overlap are found.
            MissingParameterError: If ``theta`` is missing for a
                parameterized gate, or unexpectedly present for a
                non-parameterized one.
        """
        if not self.targets:
            raise InvalidQubitError(
                f"Operation '{self.gate_name}' at step {self.step} must "
                "have at least one target qubit."
            )
        if any(index < 0 for index in (*self.targets, *self.controls)):
            raise InvalidQubitError(
                f"Operation '{self.gate_name}' at step {self.step} has a "
                "negative qubit index."
            )
        if len(set(self.targets)) != len(self.targets):
            raise DuplicateQubitError(
                f"Operation '{self.gate_name}' at step {self.step} has "
                f"duplicate target qubits: {self.targets}."
            )
        if len(set(self.controls)) != len(self.controls):
            raise DuplicateQubitError(
                f"Operation '{self.gate_name}' at step {self.step} has "
                f"duplicate control qubits: {self.controls}."
            )
        overlap = set(self.targets) & set(self.controls)
        if overlap:
            raise DuplicateQubitError(
                f"Operation '{self.gate_name}' at step {self.step} has "
                f"qubit(s) {sorted(overlap)} used as both target and "
                "control."
            )

        canonical = self.gate_name.strip().upper()
        is_parameterized = canonical in _PARAMETERIZED_GATES
        if is_parameterized and self.theta is None:
            raise MissingParameterError(
                f"Gate '{self.gate_name}' at step {self.step} is "
                "parameterized and requires a 'theta' value."
            )
        if not is_parameterized and self.theta is not None:
            raise MissingParameterError(
                f"Gate '{self.gate_name}' at step {self.step} is not "
                f"parameterized and must not be given a 'theta' value "
                f"(got {self.theta!r})."
            )

    @property
    def num_qubits(self) -> int:
        """int: Total number of distinct qubits this operation touches."""
        return len(self.targets) + len(self.controls)

    @property
    def all_qubits(self) -> tuple[int, ...]:
        """tuple[int, ...]: Controls followed by targets, the ordering
        used by ``gate_engine.py`` when expanding the gate's matrix.
        """
        return (*self.controls, *self.targets)

    def to_dict(self) -> dict[str, Any]:
        """Serializes this operation to a plain, JSON-friendly dict.

        Returns:
            A dict with keys ``gate_name``, ``targets``, ``controls``,
            ``theta``, and ``step``.
        """
        return {
            "gate_name": self.gate_name,
            "targets": list(self.targets),
            "controls": list(self.controls),
            "theta": self.theta,
            "step": self.step,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CircuitOperation:
        """Builds a `CircuitOperation` from a dict produced by `to_dict`.

        Args:
            data: A mapping with keys ``gate_name``, ``targets``,
                ``controls``, ``theta``, and ``step``.

        Returns:
            The reconstructed `CircuitOperation`.

        Raises:
            KeyError: If a required key is missing.
            CircuitError: If the reconstructed operation fails its own
                validation (see `__post_init__`).
        """
        return cls(
            gate_name=data["gate_name"],
            targets=tuple(data["targets"]),
            controls=tuple(data.get("controls", ())),
            theta=data.get("theta"),
            step=data["step"],
        )

    def __repr__(self) -> str:
        """Returns an unambiguous, developer-facing representation."""
        parts = [f"gate={self.gate_name!r}", f"targets={list(self.targets)}"]
        if self.controls:
            parts.append(f"controls={list(self.controls)}")
        if self.theta is not None:
            parts.append(f"theta={self.theta:.6f}")
        parts.append(f"step={self.step}")
        return f"CircuitOperation({', '.join(parts)})"


# ==========================================================================
# Circuit
# ==========================================================================
class Circuit:
    """A stateless, serializable description of a quantum circuit.

    A `Circuit` stores an ordered list of :class:`CircuitOperation`
    entries for a fixed-size qubit register (1-4 qubits). It validates
    every operation as it is added but never simulates the circuit --
    that responsibility belongs to ``gate_engine.py``.

    Attributes:
        num_qubits: Size of the qubit register this circuit is defined
            over.

    Example:
        >>> circuit = Circuit(2)
        >>> circuit.h(0)  # doctest: +SKIP
        >>> circuit.cnot(0, 1)  # doctest: +SKIP
        >>> circuit.gate_count
        2
    """

    #: Serialization schema version written by `to_dict`/`to_json`.
    #: Bump this if the on-disk/wire dict shape ever changes in a way
    #: future tooling (``qasm.py``, ``ai_analyzer.py``) needs to branch
    #: on; `from_dict` currently accepts and ignores it.
    SCHEMA_VERSION: int = 1

    def __init__(self, num_qubits: int) -> None:
        """Initializes an empty circuit over ``num_qubits`` qubits.

        Args:
            num_qubits: Number of qubits in the register. Must satisfy
                ``1 <= num_qubits <= 4``.

        Raises:
            ValueError: If ``num_qubits`` is not an integer, or is
                outside the supported ``[1, 4]`` range.
        """
        if not isinstance(num_qubits, int) or isinstance(num_qubits, bool):
            raise ValueError(
                f"num_qubits must be an int, got {type(num_qubits).__name__}."
            )
        if not (MIN_QUBITS <= num_qubits <= MAX_QUBITS):
            raise ValueError(
                f"num_qubits must be between {MIN_QUBITS} and {MAX_QUBITS} "
                f"(inclusive); got {num_qubits}."
            )
        self._num_qubits: int = num_qubits
        self._operations: list[CircuitOperation] = []
        logger.debug("Created Circuit(num_qubits=%d)", num_qubits)

    # ----------------------------------------------------------------
    # Core mutation: add_gate
    # ----------------------------------------------------------------
    def add_gate(
        self,
        gate_name: str,
        targets: list[int] | tuple[int, ...],
        controls: list[int] | tuple[int, ...] | None = None,
        theta: float | None = None,
    ) -> CircuitOperation:
        """Appends a gate application to the circuit.

        This method only records the operation; it never executes the
        gate against a state.

        Args:
            gate_name: Gate name or alias understood by
                :func:`simulator.gates.get_gate` (e.g. ``"H"``,
                ``"cnot"``, ``"Toffoli"``, ``"RX"``).
            targets: Target qubit indices the gate acts on directly
                (excluding any controls).
            controls: Optional control qubit indices. Defaults to an
                empty tuple for uncontrolled gates.
            theta: Rotation/phase angle in radians. Required for
                parameterized gates (``RX``, ``RY``, ``RZ``,
                ``PHASE``); must be omitted otherwise.

        Returns:
            The `CircuitOperation` that was appended.

        Raises:
            InvalidGateError: If ``gate_name`` is not recognized.
            InvalidQubitError: If any qubit index is out of range for
                this circuit's register, ``targets`` is empty, or the
                total number of qubits does not match the gate's
                arity.
            DuplicateQubitError: If ``targets``/``controls`` contain
                duplicates or overlap with each other.
            MissingParameterError: If ``theta`` is missing for a
                parameterized gate or supplied for a
                non-parameterized one.
        """
        operation = self._build_operation(
            gate_name, targets, controls, theta, step=len(self._operations)
        )
        self._operations.append(operation)
        logger.debug("Added operation: %r", operation)
        return operation

    def _build_operation(
        self,
        gate_name: str,
        targets: list[int] | tuple[int, ...],
        controls: list[int] | tuple[int, ...] | None,
        theta: float | None,
        step: int,
    ) -> CircuitOperation:
        """Validates and constructs a `CircuitOperation` for this circuit.

        Shared by `add_gate`, `insert_gate`, and `replace_gate` so the
        qubit-range and gate-arity validation lives in exactly one
        place instead of being duplicated across mutation methods.

        Args:
            gate_name: Gate name or alias understood by
                :func:`simulator.gates.get_gate`.
            targets: Target qubit indices (excluding controls).
            controls: Optional control qubit indices.
            theta: Rotation/phase angle in radians, if applicable.
            step: Position this operation will occupy once inserted.

        Returns:
            A validated `CircuitOperation`, not yet stored anywhere.

        Raises:
            InvalidGateError: If ``gate_name`` is not recognized.
            InvalidQubitError: If any qubit index is out of range for
                this circuit's register, ``targets`` is empty, or the
                total number of qubits does not match the gate's
                arity.
            DuplicateQubitError: If ``targets``/``controls`` contain
                duplicates or overlap with each other.
            MissingParameterError: If ``theta`` is missing for a
                parameterized gate or supplied for a
                non-parameterized one.
        """
        targets_tuple = tuple(targets)
        controls_tuple = tuple(controls) if controls else ()

        gate = self._resolve_gate(gate_name, theta)

        for index in (*targets_tuple, *controls_tuple):
            if not (0 <= index < self._num_qubits):
                raise InvalidQubitError(
                    f"Qubit index {index} is out of range for a "
                    f"{self._num_qubits}-qubit circuit."
                )

        expected = gate.num_qubits
        actual = len(targets_tuple) + len(controls_tuple)
        if actual != expected:
            raise InvalidQubitError(
                f"Gate '{gate_name}' acts on {expected} qubit(s); got "
                f"{actual} (targets={list(targets_tuple)}, "
                f"controls={list(controls_tuple)})."
            )

        return CircuitOperation(
            gate_name=gate_name,
            targets=targets_tuple,
            controls=controls_tuple,
            theta=theta,
            step=step,
        )

    @staticmethod
    def _resolve_gate(gate_name: str, theta: float | None) -> Any:
        """Looks up a gate definition, translating lookup failures.

        Args:
            gate_name: Gate name or alias.
            theta: Angle to pass through for parameterized gates.

        Returns:
            The resolved `simulator.gates.Gate` instance.

        Raises:
            InvalidGateError: If ``gate_name`` is not recognized.
            MissingParameterError: If a parameterized gate is missing
                its required ``theta``.
        """
        if not isinstance(gate_name, str) or not gate_name.strip():
            raise InvalidGateError("gate_name must be a non-empty string.")
        try:
            return get_gate(gate_name, theta=theta)
        except ValueError as exc:
            message = str(exc)
            if "requires a 'theta'" in message:
                raise MissingParameterError(message) from exc
            raise InvalidGateError(message) from exc

    # ----------------------------------------------------------------
    # Convenience gate methods
    # ----------------------------------------------------------------
    def h(self, target: int) -> CircuitOperation:
        """Applies a Hadamard gate to ``target``.

        Args:
            target: Qubit index to act on.

        Returns:
            The recorded `CircuitOperation`.
        """
        return self.add_gate("H", [target])

    def x(self, target: int) -> CircuitOperation:
        """Applies a Pauli-X (NOT) gate to ``target``.

        Args:
            target: Qubit index to act on.

        Returns:
            The recorded `CircuitOperation`.
        """
        return self.add_gate("X", [target])

    def y(self, target: int) -> CircuitOperation:
        """Applies a Pauli-Y gate to ``target``.

        Args:
            target: Qubit index to act on.

        Returns:
            The recorded `CircuitOperation`.
        """
        return self.add_gate("Y", [target])

    def z(self, target: int) -> CircuitOperation:
        """Applies a Pauli-Z gate to ``target``.

        Args:
            target: Qubit index to act on.

        Returns:
            The recorded `CircuitOperation`.
        """
        return self.add_gate("Z", [target])

    def s(self, target: int) -> CircuitOperation:
        """Applies an S (pi/2 phase) gate to ``target``.

        Args:
            target: Qubit index to act on.

        Returns:
            The recorded `CircuitOperation`.
        """
        return self.add_gate("S", [target])

    def t(self, target: int) -> CircuitOperation:
        """Applies a T (pi/4 phase) gate to ``target``.

        Args:
            target: Qubit index to act on.

        Returns:
            The recorded `CircuitOperation`.
        """
        return self.add_gate("T", [target])

    def measure(self, target: int) -> CircuitOperation:
        """Applies a Measurement operation to ``target``.

        Args:
            target: Qubit index to act on.

        Returns:
            The recorded `CircuitOperation`.
        """
        return self.add_gate("MEASURE", [target])

    def rx(self, target: int, theta: float) -> CircuitOperation:
        """Applies an RX(theta) rotation to ``target``.

        Args:
            target: Qubit index to act on.
            theta: Rotation angle in radians.

        Returns:
            The recorded `CircuitOperation`.
        """
        return self.add_gate("RX", [target], theta=theta)

    def ry(self, target: int, theta: float) -> CircuitOperation:
        """Applies an RY(theta) rotation to ``target``.

        Args:
            target: Qubit index to act on.
            theta: Rotation angle in radians.

        Returns:
            The recorded `CircuitOperation`.
        """
        return self.add_gate("RY", [target], theta=theta)

    def rz(self, target: int, theta: float) -> CircuitOperation:
        """Applies an RZ(theta) rotation to ``target``.

        Args:
            target: Qubit index to act on.
            theta: Rotation angle in radians.

        Returns:
            The recorded `CircuitOperation`.
        """
        return self.add_gate("RZ", [target], theta=theta)

    def phase(self, target: int, theta: float) -> CircuitOperation:
        """Applies a Phase(theta) gate to ``target``.

        Args:
            target: Qubit index to act on.
            theta: Phase angle in radians.

        Returns:
            The recorded `CircuitOperation`.
        """
        return self.add_gate("PHASE", [target], theta=theta)

    def cnot(self, control: int, target: int) -> CircuitOperation:
        """Applies a controlled-NOT gate.

        Args:
            control: Control qubit index.
            target: Target qubit index.

        Returns:
            The recorded `CircuitOperation`.
        """
        return self.add_gate("CNOT", [target], controls=[control])

    def cz(self, control: int, target: int) -> CircuitOperation:
        """Applies a controlled-Z gate.

        Args:
            control: Control qubit index.
            target: Target qubit index.

        Returns:
            The recorded `CircuitOperation`.
        """
        return self.add_gate("CZ", [target], controls=[control])

    def swap(self, q1: int, q2: int) -> CircuitOperation:
        """Applies a SWAP gate, exchanging two qubits' states.

        Args:
            q1: First qubit index.
            q2: Second qubit index.

        Returns:
            The recorded `CircuitOperation`.
        """
        return self.add_gate("SWAP", [q1, q2])

    def ccx(self, control1: int, control2: int, target: int) -> CircuitOperation:
        """Applies a Toffoli (CCX) gate.

        Args:
            control1: First control qubit index.
            control2: Second control qubit index.
            target: Target qubit index.

        Returns:
            The recorded `CircuitOperation`.
        """
        return self.add_gate("CCX", [target], controls=[control1, control2])

    def cswap(self, control: int, q1: int, q2: int) -> CircuitOperation:
        """Applies a Fredkin (CSWAP) gate.

        Args:
            control: Control qubit index.
            q1: First swapped qubit index.
            q2: Second swapped qubit index.

        Returns:
            The recorded `CircuitOperation`.
        """
        return self.add_gate("CSWAP", [q1, q2], controls=[control])

    # ----------------------------------------------------------------
    # Removal / clearing
    # ----------------------------------------------------------------
    def remove_gate(self, index: int) -> CircuitOperation:
        """Removes and returns the operation at ``index``.

        Remaining operations after ``index`` have their ``step`` value
        recomputed so the ``step`` field always matches each
        operation's position in the list.

        Args:
            index: Position of the operation to remove.

        Returns:
            The removed `CircuitOperation`.

        Raises:
            IndexError: If ``index`` is out of range for the current
                operation list.
        """
        if not (-len(self._operations) <= index < len(self._operations)):
            raise IndexError(
                f"remove_gate index {index} is out of range for a circuit "
                f"with {len(self._operations)} operation(s)."
            )
        removed = self._operations.pop(index)
        self._renumber_steps()
        logger.debug("Removed operation: %r", removed)
        return removed

    def clear(self) -> None:
        """Removes all operations from the circuit, in place."""
        self._operations.clear()
        logger.debug("Cleared all operations.")

    def insert_gate(
        self,
        index: int,
        gate_name: str,
        targets: list[int] | tuple[int, ...],
        controls: list[int] | tuple[int, ...] | None = None,
        theta: float | None = None,
    ) -> CircuitOperation:
        """Inserts a gate application at ``index``, shifting later ops.

        Unlike `add_gate` (which always appends), this lets a caller
        splice a gate into the middle of an existing circuit -- for
        example, a future ``optimizer.py`` pass inserting a barrier or
        correction gate between two existing operations.

        Args:
            index: Position the new operation should occupy. Every
                existing operation currently at or after ``index`` is
                shifted one step later. Supports the same range as
                ``list.insert``, i.e. ``0 <= index <= len(circuit)``
                (``index == len(circuit)`` behaves like `add_gate`).
            gate_name: Gate name or alias understood by
                :func:`simulator.gates.get_gate`.
            targets: Target qubit indices (excluding controls).
            controls: Optional control qubit indices.
            theta: Rotation/phase angle in radians, if applicable.

        Returns:
            The `CircuitOperation` that was inserted.

        Raises:
            IndexError: If ``index`` is outside ``[0, len(circuit)]``.
            InvalidGateError: If ``gate_name`` is not recognized.
            InvalidQubitError: If any qubit index is out of range or
                the qubit count doesn't match the gate's arity.
            DuplicateQubitError: If targets/controls contain
                duplicates or overlap with each other.
            MissingParameterError: If ``theta`` is missing/unexpected.
        """
        if not (0 <= index <= len(self._operations)):
            raise IndexError(
                f"insert_gate index {index} is out of range for a circuit "
                f"with {len(self._operations)} operation(s)."
            )
        operation = self._build_operation(gate_name, targets, controls, theta, index)
        self._operations.insert(index, operation)
        self._renumber_steps()
        logger.debug("Inserted operation at %d: %r", index, operation)
        return self._operations[index]

    def replace_gate(
        self,
        index: int,
        gate_name: str,
        targets: list[int] | tuple[int, ...],
        controls: list[int] | tuple[int, ...] | None = None,
        theta: float | None = None,
    ) -> CircuitOperation:
        """Replaces the operation at ``index`` with a new one, in place.

        The circuit's length and every other operation's ``step`` are
        left unchanged; only the operation at ``index`` is swapped out.

        Args:
            index: Position of the operation to replace. Supports
                negative indices, as with ``list.__setitem__``.
            gate_name: Gate name or alias for the replacement gate.
            targets: Target qubit indices (excluding controls) for the
                replacement gate.
            controls: Optional control qubit indices.
            theta: Rotation/phase angle in radians, if applicable.

        Returns:
            The new `CircuitOperation` now stored at ``index``.

        Raises:
            IndexError: If ``index`` is out of range for the current
                operation list.
            InvalidGateError: If ``gate_name`` is not recognized.
            InvalidQubitError: If any qubit index is out of range or
                the qubit count doesn't match the gate's arity.
            DuplicateQubitError: If targets/controls contain
                duplicates or overlap with each other.
            MissingParameterError: If ``theta`` is missing/unexpected.
        """
        if not (-len(self._operations) <= index < len(self._operations)):
            raise IndexError(
                f"replace_gate index {index} is out of range for a circuit "
                f"with {len(self._operations)} operation(s)."
            )
        normalized_index = index if index >= 0 else index + len(self._operations)
        operation = self._build_operation(
            gate_name, targets, controls, theta, normalized_index
        )
        old_operation = self._operations[normalized_index]
        self._operations[normalized_index] = operation
        logger.debug("Replaced operation %r with %r", old_operation, operation)
        return operation

    def copy(self) -> Circuit:
        """Creates an independent, deep-enough clone of this circuit.

        `CircuitOperation` instances are immutable (frozen dataclasses),
        so it is safe -- and cheaper than a full ``copy.deepcopy`` --
        to share them between the original and the clone; only the
        mutable ``_operations`` list itself needs a fresh copy.

        Returns:
            A new `Circuit` with the same `num_qubits` and an
            independent copy of the operation list. Mutating the
            clone (e.g. via `add_gate`, `remove_gate`, `clear`) never
            affects the original, and vice versa.
        """
        clone = Circuit(self._num_qubits)
        clone._operations = list(self._operations)
        return clone

    def clone(self) -> Circuit:
        """Alias for `copy`, provided for readability at call sites.

        Returns:
            See `copy`.
        """
        return self.copy()

    def _renumber_steps(self) -> None:
        """Rebuilds ``self._operations`` so each ``step`` matches its
        index in the list. Necessary because `CircuitOperation` is
        frozen (a `step` value cannot be mutated after creation).
        """
        self._operations = [
            CircuitOperation(
                gate_name=op.gate_name,
                targets=op.targets,
                controls=op.controls,
                theta=op.theta,
                step=new_index,
            )
            for new_index, op in enumerate(self._operations)
        ]

    # ----------------------------------------------------------------
    # Read-only properties
    # ----------------------------------------------------------------
    @property
    def num_qubits(self) -> int:
        """int: Size of the qubit register this circuit is defined over."""
        return self._num_qubits

    @property
    def operations(self) -> tuple[CircuitOperation, ...]:
        """tuple[CircuitOperation, ...]: Ordered, read-only view of the
        circuit's operations.
        """
        return tuple(self._operations)

    @property
    def gate_count(self) -> int:
        """int: Total number of operations recorded on this circuit."""
        return len(self._operations)

    @property
    def depth(self) -> int:
        """int: Circuit depth.

        This is currently a simple placeholder equal to the number of
        operations; per-qubit scheduling (packing independent gates
        into the same "layer") is left to a future optimizer module.

        Note:
            Kept as-is for backward compatibility with existing
            callers. See `circuit_depth` for a depth calculation that
            actually packs operations on disjoint qubits into shared
            layers.
        """
        return len(self._operations)

    @property
    def circuit_depth(self) -> int:
        """int: Circuit depth computed via greedy layer scheduling.

        Unlike `depth` (an alias for `gate_count`), this packs
        operations that act on disjoint qubits into the same layer,
        the same way a transpiler or scheduler would: each operation
        starts in the layer right after the latest layer any of its
        qubits were last used in. This gives a much more meaningful
        notion of "how many sequential time-steps does this circuit
        need" than simply counting operations.

        Returns:
            The number of layers required to schedule every operation,
            respecting per-qubit ordering. ``0`` for an empty circuit.
        """
        next_free_layer = [0] * self._num_qubits
        max_layer_used = 0
        for op in self._operations:
            qubits = op.all_qubits
            start_layer = max((next_free_layer[q] for q in qubits), default=0)
            finish_layer = start_layer + 1
            for q in qubits:
                next_free_layer[q] = finish_layer
            max_layer_used = max(max_layer_used, finish_layer)
        return max_layer_used

    @property
    def single_qubit_gate_count(self) -> int:
        """int: Number of operations acting on exactly one qubit.

        Counts by `CircuitOperation.num_qubits`, so a controlled gate
        (e.g. `CNOT`) is never counted here even though its target
        alone is a single qubit -- the control makes it multi-qubit.
        """
        return sum(1 for op in self._operations if op.num_qubits == 1)

    @property
    def multi_qubit_gate_count(self) -> int:
        """int: Number of operations acting on two or more qubits
        (controlled gates, `SWAP`, `CCX`, `CSWAP`, etc.).
        """
        return sum(1 for op in self._operations if op.num_qubits > 1)

    def qubit_usage(self) -> dict[int, int]:
        """Counts how many operations touch each qubit in the register.

        Useful for spotting idle qubits (count of ``0``) or hotspots
        before handing a circuit to an optimizer or a visualizer.

        Returns:
            A dict mapping every qubit index in ``range(num_qubits)``
            to the number of operations (as either a target or a
            control) that touch it. Qubits that are never used still
            appear, mapped to ``0``.
        """
        usage = {qubit: 0 for qubit in range(self._num_qubits)}
        for op in self._operations:
            for qubit in op.all_qubits:
                usage[qubit] += 1
        return usage

    @property
    def active_qubit_indices(self) -> list[int]:
        """list[int]: Qubit indices that participate in at least one operation."""
        usage = self.qubit_usage()
        return [q for q, count in usage.items() if count > 0]

    @property
    def active_qubit_count(self) -> int:
        """int: Number of active qubits in the circuit."""
        return len(self.active_qubit_indices)

    @property
    def qubit_utilization(self) -> float:
        """float: Percentage of qubits in the register that are active."""
        if self._num_qubits <= 0:
            return 0.0
        return (self.active_qubit_count / self._num_qubits) * 100.0


    # ----------------------------------------------------------------
    # Summary
    # ----------------------------------------------------------------
    def summary(self) -> str:
        """Builds a human-readable, multi-line summary of the circuit.

        Returns:
            A formatted string listing the number of qubits, gate
            count, depth, and each operation in order.
        """
        lines = [
            "Circuit Summary",
            "===============",
            f"Number of qubits : {self._num_qubits}",
            f"Gate count        : {self.gate_count}",
            f"Depth             : {self.depth}",
            f"Circuit depth     : {self.circuit_depth}",
            f"Single-qubit gates: {self.single_qubit_gate_count}",
            f"Multi-qubit gates : {self.multi_qubit_gate_count}",
            "Operations:",
        ]
        if not self._operations:
            lines.append("  (no operations)")
        else:
            for op in self._operations:
                lines.append(f"  [{op.step}] {op!r}")
        return "\n".join(lines)

    # ----------------------------------------------------------------
    # Visualization
    # ----------------------------------------------------------------
    def to_ascii(self) -> str:
        """Renders the circuit as a simple text-based wire diagram.

        Each operation occupies one column, in program order (this is
        intentionally *not* the packed layering used by
        `circuit_depth` -- the ASCII view mirrors ``operations``
        one-for-one so what you see matches what `summary()` and
        `export_python()` describe). Within a column:

            * Control qubits are drawn as ``■``.
            * `SWAP`/`CSWAP` (Fredkin) qubits are drawn as ``x``.
            * Every other target qubit shows the gate's short
              `simulator.gates.Gate.symbol` (e.g. ``H``, ``RX``).
            * Any qubit strictly between the topmost and bottommost
              qubit touched by a multi-qubit operation, but not itself
              a target/control, shows a ``│`` connector.

        Returns:
            A multi-line string with one row per qubit wire (``q0``,
            ``q1``, ...), e.g.::

                q0 ──H────■────
                q1 ───────X────

        Example:
            >>> circuit = Circuit(2)
            >>> circuit.h(0)  # doctest: +SKIP
            >>> circuit.cnot(0, 1)  # doctest: +SKIP
            >>> print(circuit.to_ascii())  # doctest: +SKIP
            q0 ──H────■────
            q1 ───────X────
        """
        label_width = max(len(f"q{i}") for i in range(self._num_qubits)) + 1
        wires = [f"q{i}".ljust(label_width) for i in range(self._num_qubits)]

        if not self._operations:
            return "\n".join(wire + "─" * 4 for wire in wires)

        swap_like_gates = {"SWAP", "CSWAP", "FREDKIN"}
        for op in self._operations:
            column = self._render_column(op, swap_like_gates)
            col_width = max((len(symbol) for symbol in column.values()), default=1) + 2
            touched = sorted(op.all_qubits)
            top, bottom = touched[0], touched[-1]
            for qubit in range(self._num_qubits):
                if qubit in column:
                    segment = column[qubit].center(col_width, "─")
                elif top < qubit < bottom:
                    segment = "│".center(col_width, "─")
                else:
                    segment = "─" * col_width
                wires[qubit] += segment

        return "\n".join(wires)

    @staticmethod
    def _render_column(
        op: CircuitOperation, swap_like_gates: frozenset[str] | set[str]
    ) -> dict[int, str]:
        """Builds the ``{qubit_index: symbol}`` mapping for one ASCII column.

        Args:
            op: The operation this column represents.
            swap_like_gates: Canonical gate names (e.g. ``"SWAP"``)
                whose targets should render as ``x`` rather than the
                gate's registered symbol.

        Returns:
            A dict mapping each qubit touched by ``op`` to the single
            symbol that should be drawn on that qubit's wire.
        """
        column: dict[int, str] = {control: "■" for control in op.controls}
        canonical = op.gate_name.strip().upper()

        if canonical in swap_like_gates:
            for target in op.targets:
                column[target] = "x"
            return column

        try:
            symbol = get_gate(op.gate_name, theta=op.theta).symbol
        except Exception:  # pragma: no cover - defensive fallback
            symbol = op.gate_name[:1].upper()
        for target in op.targets:
            column[target] = symbol
        return column

    # ----------------------------------------------------------------
    # Serialization
    # ----------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        """Serializes the circuit to a plain, JSON-friendly dict.

        Returns:
            A dict with keys ``schema_version``, ``num_qubits``, and
            ``operations`` (a list of operation dicts, see
            `CircuitOperation.to_dict`). ``schema_version`` is
            informational metadata for downstream consumers (e.g. a
            future ``qasm.py`` exporter or ``ai_analyzer.py``) and is
            ignored by `from_dict`, so old payloads without it still
            load correctly.
        """
        return {
            "schema_version": self.SCHEMA_VERSION,
            "num_qubits": self._num_qubits,
            "operations": [op.to_dict() for op in self._operations],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Circuit:
        """Reconstructs a `Circuit` from a dict produced by `to_dict`.

        Args:
            data: A mapping with keys ``num_qubits`` and ``operations``.
                An optional ``schema_version`` key is accepted but
                currently ignored, so both old (pre-versioned) and new
                payloads load identically.

        Returns:
            The reconstructed `Circuit`, with operations re-added via
            `add_gate` so all normal validation still applies.

        Raises:
            KeyError: If a required key is missing.
            CircuitError: If any operation fails validation.
            ValueError: If ``num_qubits`` is invalid.
        """
        circuit = cls(data["num_qubits"])
        for op_data in data.get("operations", []):
            circuit.add_gate(
                gate_name=op_data["gate_name"],
                targets=op_data["targets"],
                controls=op_data.get("controls", []),
                theta=op_data.get("theta"),
            )
        return circuit

    def to_json(self, *, indent: int | None = 2) -> str:
        """Serializes the circuit to a JSON string.

        Args:
            indent: Indentation level passed to `json.dumps`. Defaults
                to ``2`` for readability; pass ``None`` for compact
                output.

        Returns:
            A JSON string preserving the number of qubits, operations,
            and theta values.
        """
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_json(cls, payload: str) -> Circuit:
        """Reconstructs a `Circuit` from a JSON string produced by
        `to_json`.

        Args:
            payload: JSON text as produced by `to_json`.

        Returns:
            The reconstructed `Circuit`.

        Raises:
            json.JSONDecodeError: If ``payload`` is not valid JSON.
            CircuitError: If any operation fails validation.
            ValueError: If ``num_qubits`` is invalid.
        """
        return cls.from_dict(json.loads(payload))

    # ----------------------------------------------------------------
    # Code export
    # ----------------------------------------------------------------
    def export_python(self) -> str:
        """Renders this circuit as executable Python source code.

        The output re-creates the circuit using the same fluent
        convenience methods (`h`, `cnot`, `rx`, ...) wherever a
        one-to-one mapping exists, falling back to `add_gate` for
        anything else (e.g. an unusual control/target combination).

        Returns:
            A string of Python source code, suitable for display in
            the "Generated Code" panel of the frontend.

        Example:
            >>> circuit = Circuit(2)
            >>> circuit.h(0)  # doctest: +SKIP
            >>> circuit.cnot(0, 1)  # doctest: +SKIP
            >>> print(circuit.export_python())  # doctest: +SKIP
            circuit = Circuit(2)
            circuit.h(0)
            circuit.cnot(0, 1)
        """
        lines = [f"circuit = Circuit({self._num_qubits})"]
        for op in self._operations:
            lines.append(self._export_operation_line(op))
        return "\n".join(lines)

    @staticmethod
    def _export_operation_line(op: CircuitOperation) -> str:
        """Renders a single `CircuitOperation` as a Python source line.

        Args:
            op: The operation to render.

        Returns:
            A single line of Python source, e.g. ``circuit.h(0)`` or
            ``circuit.rx(1, 1.5708)``.
        """
        canonical = op.gate_name.strip().upper()
        targets = op.targets
        controls = op.controls

        single_target_methods = {
            "H": "h", "X": "x", "Y": "y", "Z": "z", "S": "s", "T": "t",
            "MEASURE": "measure", "M": "measure", "MEASUREMENT": "measure",
        }
        parameterized_methods = {
            "RX": "rx", "RY": "ry", "RZ": "rz",
            "PHASE": "phase", "P": "phase", "U1": "phase",
        }

        if canonical in single_target_methods and not controls:
            return f"circuit.{single_target_methods[canonical]}({targets[0]})"
        if canonical in parameterized_methods and not controls:
            return (
                f"circuit.{parameterized_methods[canonical]}"
                f"({targets[0]}, {op.theta})"
            )
        if canonical in {"CNOT", "CX"} and len(controls) == 1:
            return f"circuit.cnot({controls[0]}, {targets[0]})"
        if canonical == "CZ" and len(controls) == 1:
            return f"circuit.cz({controls[0]}, {targets[0]})"
        if canonical == "SWAP" and not controls:
            return f"circuit.swap({targets[0]}, {targets[1]})"
        if canonical in {"CCX", "TOFFOLI", "CCNOT"} and len(controls) == 2:
            return f"circuit.ccx({controls[0]}, {controls[1]}, {targets[0]})"
        if canonical in {"CSWAP", "FREDKIN"} and len(controls) == 1:
            return f"circuit.cswap({controls[0]}, {targets[0]}, {targets[1]})"

        # Fallback for anything without a dedicated convenience method.
        args = [f"{op.gate_name!r}", f"{list(targets)}"]
        if controls:
            args.append(f"controls={list(controls)}")
        if op.theta is not None:
            args.append(f"theta={op.theta}")
        return f"circuit.add_gate({', '.join(args)})"

    # ----------------------------------------------------------------
    # Dunder methods
    # ----------------------------------------------------------------
    def __len__(self) -> int:
        """Returns the number of operations in the circuit."""
        return len(self._operations)

    def __iter__(self) -> Iterator[CircuitOperation]:
        """Iterates over the circuit's operations, in order."""
        return iter(self._operations)

    def __repr__(self) -> str:
        """Returns an unambiguous, developer-facing representation."""
        return (
            f"Circuit(num_qubits={self._num_qubits}, "
            f"gate_count={self.gate_count})"
        )

    def __str__(self) -> str:
        """Returns the same formatted summary as `summary()`."""
        return self.summary()

    def __eq__(self, other: object) -> bool:
        """Compares two circuits by qubit count and operation sequence.

        Args:
            other: Object to compare against.

        Returns:
            ``True`` if ``other`` is a `Circuit` with the same
            `num_qubits` and an identical, order-sensitive sequence of
            operations; ``False`` otherwise (including for non-Circuit
            objects).
        """
        if not isinstance(other, Circuit):
            return NotImplemented
        return (
            self._num_qubits == other._num_qubits
            and self.operations == other.operations
        )

    def __hash__(self) -> int:
        """Returns a hash consistent with `__eq__`.

        Based on `num_qubits` and the (immutable) operation tuple, so
        two equal circuits always hash equally.
        """
        return hash((self._num_qubits, self.operations))
