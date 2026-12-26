"""gate_engine.py

Gate Engine for QuantumSim.

This module is responsible for *executing* quantum gates against an
:class:`~simulator.statevector.StateVector` -- i.e. taking a gate
definition (from ``simulator.gates``) plus a set of target qubit
indices, expanding that gate into the correct operator for an
``n``-qubit register, and evolving the state accordingly.

Division of responsibility (see also the note at the top of
``gates.py``):

    * ``qubit.py``        -- single-qubit state + local gate application.
    * ``statevector.py``  -- n-qubit state storage, normalization,
                              measurement statistics, and the low-level
                              ``apply_unitary`` hook used to mutate the
                              amplitudes of arbitrary target qubits.
    * ``gates.py``        -- gate *definitions* (matrices + metadata),
                              never applies itself to a state.
    * ``gate_engine.py``  -- (this module) turns a ``Gate`` + a set of
                              target qubit indices into a full
                              ``2**n x 2**n`` unitary and drives the
                              state evolution ``|psi'> = U |psi>``.

This module contains no UI, no Flask, and no React code. It is a pure
computational layer built only from the Python standard library and
NumPy, and it only *reuses* the public APIs already exposed by
``qubit.py``, ``statevector.py``, ``gates.py``, and ``utils.py`` --
none of those files are modified.

Beyond single-gate execution, this module also provides:

    * :meth:`GateEngine.apply_operations` -- efficient, sequential
      execution of an entire circuit's worth of operations (anything
      shaped like ``simulator.circuit.CircuitOperation``, a mapping, or
      a plain tuple) in one call, with per-operation error context and
      aggregate :class:`ExecutionStats`.
    * Structured logging (``logging.getLogger(__name__)``) so callers
      can opt into step-by-step tracing (``"Applying H gate..."``,
      ``"Execution complete."``) without any change to return values.
    * A generic (non-hardcoded) gate-expansion path -- see
      :meth:`GateEngine.expand_gate` -- so gates of any arity up to
      :data:`MAX_SUPPORTED_QUBITS` are supported even without a
      dedicated ``apply_<n>_qubit_gate`` convenience method.
    * A documented extension point (:data:`GateEngine._array_module`)
      for future accelerated backends (CuPy, JAX, sparse solvers, ...).
"""
from __future__ import annotations

import functools
import logging
import time
from collections.abc import Mapping as _MappingABC
from dataclasses import dataclass
from typing import (
    Any,
    Dict,
    Iterable,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np

from simulator.gates import Gate, get_gate
from simulator.statevector import StateVector
from simulator.utils import identity as _utils_identity
from simulator.utils import is_power_of_two, tensor_product as _utils_tensor_product

# ==========================================================================
# Logging
# ==========================================================================
#: Module logger. Silent by default (standard library convention -- no
#: handlers are attached here); callers who want to see the engine's
#: step-by-step trace ("Applying H gate...", "Execution complete.")
#: should configure logging normally, e.g.::
#:
#:     import logging
#:     logging.basicConfig(level=logging.DEBUG)
#:
#: or pass ``verbose=True`` to :class:`GateEngine` to have its own
#: steps logged at ``INFO`` instead of ``DEBUG`` regardless of the
#: root logger's configured level for other modules.
logger = logging.getLogger(__name__)

# ==========================================================================
# Constants
# ==========================================================================
#: QuantumSim currently supports simulation of up to this many qubits
#: (matches the ceiling already enforced by ``StateVector``).
MAX_SUPPORTED_QUBITS: int = 4

#: Gate qubit-arity -> name of the dedicated ``apply_*`` convenience
#: method that handles it. This table is intentionally *not* the only
#: way a gate can be executed: :meth:`GateEngine.apply_gate` falls back
#: to a fully generic, arity-agnostic execution path (see
#: :meth:`GateEngine._apply_expanded_gate`) for any gate whose arity is
#: not listed here, so a future 4-qubit (or larger, up to
#: :data:`MAX_SUPPORTED_QUBITS`) gate works immediately -- no new entry
#: or new ``apply_<n>_qubit_gate`` method is required. Entries here
#: exist purely so that the common, named arities keep their own
#: documented, directly-callable methods (useful for readability and
#: for call sites that want the arity-specific docstring / type hints).
_ARITY_DISPATCH: Dict[int, str] = {
    1: "apply_single_qubit_gate",
    2: "apply_two_qubit_gate",
    3: "apply_three_qubit_gate",
}


# ==========================================================================
# Custom exceptions
# ==========================================================================
class GateEngineError(Exception):
    """Base class for all errors raised by :class:`GateEngine`."""


class InvalidQubitIndexError(GateEngineError):
    """Raised when a target qubit index is out of range for the register.

    Covers both ``index < 0`` and ``index >= num_qubits``.
    """


class DuplicateTargetQubitError(GateEngineError):
    """Raised when the same qubit index is used more than once as a
    target for a single gate application (e.g. ``CNOT`` with control
    and target pointing at the same qubit).
    """


class QubitCountMismatchError(GateEngineError):
    """Raised when the number of target qubits supplied does not match
    the number of qubits the gate actually acts on (e.g. supplying two
    targets for a single-qubit gate, or one target for ``CNOT``).
    """


class GateExpansionError(GateEngineError):
    """Raised when a gate matrix cannot be expanded to the requested
    system size -- e.g. the gate matrix is not square, is not a power
    of two in size, or is larger than the register it is being applied
    to.
    """


class UnsupportedGateArityError(GateEngineError):
    """Raised when a gate acts on more qubits than this engine (or the
    target register) supports.

    Note that arity alone is no longer the limiting factor -- see
    :meth:`GateEngine.expand_gate`, which expands gates of *any* arity
    generically. This is now only raised when a gate's qubit count
    exceeds ``GateEngine.max_qubits`` (and therefore cannot possibly
    fit in any register this engine was configured for).
    """


class OperationExecutionError(GateEngineError):
    """Raised by :meth:`GateEngine.apply_operations` when one operation
    in a batch fails to execute.

    Wraps the triggering exception with full execution context -- which
    gate, which qubits, and at which position in the batch -- without
    discarding the original error: the underlying exception is always
    chained via ``raise ... from original_exception`` and is also
    available directly as :attr:`original_exception`.

    Attributes:
        gate_name: Name/symbol of the gate that failed to apply.
        qubits: Qubit indices (controls followed by targets, in the
            order they were passed to :meth:`GateEngine.apply_gate`)
            the failed operation targeted.
        operation_index: Zero-based position of the failed operation
            within the sequence passed to `apply_operations`.
        original_exception: The exception that triggered this failure
            (e.g. an `InvalidQubitIndexError` or a `ValueError` from
            gate resolution).
    """

    def __init__(
        self,
        gate_name: str,
        qubits: Sequence[int],
        operation_index: int,
        original_exception: BaseException,
    ) -> None:
        self.gate_name = gate_name
        self.qubits: Tuple[int, ...] = tuple(qubits)
        self.operation_index = operation_index
        self.original_exception = original_exception
        message = (
            f"Operation #{operation_index} (gate='{gate_name}', "
            f"qubits={list(self.qubits)}) failed: "
            f"{type(original_exception).__name__}: {original_exception}"
        )
        super().__init__(message)


# ==========================================================================
# Execution statistics
# ==========================================================================
@dataclass
class ExecutionStats:
    """Aggregate statistics for a single execution pass.

    Produced by :meth:`GateEngine.apply_gate` (a single operation) and
    :meth:`GateEngine.apply_operations` (a batch), and exposed via
    :attr:`GateEngine.last_stats` -- purely additive, opt-in
    information that never changes what either method returns, so
    existing call sites are unaffected.

    Attributes:
        execution_time: Wall-clock time, in seconds, spent executing.
        gates_executed: Number of operations that completed
            successfully.
        total_gates: Total number of operations attempted.
        failed_operation_index: Zero-based index of the first operation
            that raised an error, or ``None`` if every attempted
            operation succeeded.
    """

    execution_time: float = 0.0
    gates_executed: int = 0
    total_gates: int = 0
    failed_operation_index: Optional[int] = None

    @property
    def succeeded(self) -> bool:
        """bool: ``True`` if no operation failed (an empty batch counts
        as succeeded)."""
        return self.failed_operation_index is None

    def __str__(self) -> str:
        status = "ok" if self.succeeded else f"failed at #{self.failed_operation_index}"
        return (
            f"ExecutionStats(gates={self.gates_executed}/{self.total_gates}, "
            f"time={self.execution_time * 1000:.3f} ms, {status})"
        )


# ==========================================================================
# Internal helpers (module-level, cached -- shared across all
# GateEngine instances since they depend only on qubit *counts* /
# *orderings*, never on which gate is being applied)
# ==========================================================================
@functools.lru_cache(maxsize=None)
def _identity_matrix(size: int) -> np.ndarray:
    """Returns a cached ``size x size`` complex identity matrix.

    Args:
        size: Matrix dimension (``2 ** k`` for ``k`` qubits).

    Returns:
        A read-only ``size x size`` identity matrix. Callers must treat
        the returned array as immutable (it is shared across calls).
    """
    matrix = np.eye(size, dtype=complex)
    matrix.setflags(write=False)
    return matrix


@functools.lru_cache(maxsize=None)
def _basis_permutation_matrix(
    ordered_qubits: Tuple[int, ...], num_qubits: int
) -> np.ndarray:
    """Builds (and caches) the permutation matrix that reorders the
    computational basis of an ``num_qubits``-qubit register from the
    standard qubit ordering ``(0, 1, ..., num_qubits - 1)`` into the
    ordering given by ``ordered_qubits``.

    This is the linear-algebra trick that lets :meth:`GateEngine.expand_gate`
    build a full ``2**n x 2**n`` matrix for a gate acting on *arbitrary*
    (not necessarily adjacent, not necessarily ascending) target
    qubits: the gate is first expanded as if its targets were qubits
    ``0..k-1`` (i.e. ``gate (x) I_rest``), and this permutation matrix
    ``P`` conjugates that "natural-order" operator back into the
    caller's requested qubit ordering via ``P.T @ (gate (x) I_rest) @ P``.

    Args:
        ordered_qubits: A permutation of ``range(num_qubits)`` -- the
            desired qubit ordering, target qubits first (in the order
            the caller supplied them), followed by the remaining
            qubits in ascending order.
        num_qubits: Total number of qubits in the register.

    Returns:
        A ``2**num_qubits x 2**num_qubits`` real-valued (0/1) unitary
        permutation matrix, read-only and cached by argument.
    """
    dimension = 2 ** num_qubits
    matrix = np.zeros((dimension, dimension), dtype=complex)

    for old_index in range(dimension):
        # bit_of[q] = value of qubit q (qubit 0 is the most significant
        # bit), matching the convention used throughout `statevector.py`
        # and `gates.py` (e.g. CNOT's control = qubit 0 = MSB of its
        # local 2-qubit index).
        bit_of = [
            (old_index >> (num_qubits - 1 - q)) & 1 for q in range(num_qubits)
        ]

        new_index = 0
        for position, qubit in enumerate(ordered_qubits):
            new_index |= bit_of[qubit] << (num_qubits - 1 - position)

        matrix[new_index, old_index] = 1.0

    matrix.setflags(write=False)
    return matrix


# ==========================================================================
# GateEngine
# ==========================================================================
class GateEngine:
    """Executes quantum gates against a :class:`StateVector`.

    ``GateEngine`` is stateless with respect to any particular circuit:
    it holds no reference to a specific :class:`StateVector`. Each
    ``apply_*`` method is instead handed the ``StateVector`` to mutate,
    which lets a single engine instance be reused across many circuits
    / many qubit counts (up to :data:`MAX_SUPPORTED_QUBITS`) without
    re-instantiation.

    Typical usage::

        engine = GateEngine()
        state = StateVector(3)
        engine.apply_gate(state, "H", targets=[0])
        engine.apply_gate(state, "CNOT", targets=[0, 1])
        engine.apply_gate(state, "RX", targets=[2], theta=math.pi / 2)

    Batch usage (an entire circuit in one call)::

        engine = GateEngine(verbose=True)
        state = StateVector(circuit.num_qubits)
        engine.apply_operations(state, circuit.operations)
        print(engine.last_stats)  # ExecutionStats(gates=2/2, time=0.104 ms, ok)

    Extension point:
        :attr:`_array_module` documents where a future subclass could
        swap in a GPU/accelerated array library (CuPy, JAX, a sparse
        backend, ...); see its docstring for details. No such backend
        is implemented here -- this is purely a documented seam.

    Attributes:
        max_qubits: Upper bound on register size this engine will
            operate on (defaults to :data:`MAX_SUPPORTED_QUBITS`).
        verbose: When ``True``, this engine's own step-by-step trace
            ("Applying H gate...", "Execution complete.") is logged at
            ``INFO`` level instead of ``DEBUG``, so it shows up even
            with a typically-configured root logger.
    """

    __slots__ = ("max_qubits", "verbose", "_last_stats")

    #: Extension point for future accelerated backends (CuPy, JAX, a
    #: sparse-matrix simulator, GPU-resident state, ...). Every NumPy
    #: call in this module currently goes straight to the top-level
    #: ``np`` import; a subclass targeting a different backend would
    #: override this attribute *and* the handful of array-creation call
    #: sites (`_identity_matrix`, `_basis_permutation_matrix`,
    #: `expand_gate`) to build/multiply matrices with the alternate
    #: library instead, while reusing every dispatch, validation,
    #: logging, and statistics-collection code path in this class
    #: unchanged. Not implemented here by design (see module docstring).
    _array_module = np

    def __init__(
        self, max_qubits: int = MAX_SUPPORTED_QUBITS, *, verbose: bool = False
    ) -> None:
        """Initializes the gate engine.

        Args:
            max_qubits: Upper bound on the register size this engine
                will accept. Defaults to :data:`MAX_SUPPORTED_QUBITS`
                (4), matching the limit already enforced by
                :class:`StateVector`.
            verbose: When ``True``, log this engine's execution trace
                at ``INFO`` level (visible under most default logging
                configurations); when ``False`` (default), the same
                trace is logged at ``DEBUG`` level, so behavior is
                silent unless the caller opts into debug logging.

        Raises:
            ValueError: If ``max_qubits`` is not a positive integer.
        """
        if not isinstance(max_qubits, int) or max_qubits < 1:
            raise ValueError("max_qubits must be a positive integer (>= 1).")
        self.max_qubits = max_qubits
        self.verbose = verbose
        self._last_stats: Optional[ExecutionStats] = None

    # ----------------------------------------------------------------
    # Logging / statistics helpers
    # ----------------------------------------------------------------
    def _log_step(self, message: str) -> None:
        """Logs one execution step at this engine's configured level.

        Args:
            message: Human-readable trace message, e.g.
                ``"Applying H gate to qubit 0..."``.
        """
        logger.log(logging.INFO if self.verbose else logging.DEBUG, message)

    @property
    def last_stats(self) -> Optional[ExecutionStats]:
        """Optional[ExecutionStats]: Statistics from the most recently
        completed :meth:`apply_gate` or :meth:`apply_operations` call
        on this engine, or ``None`` if neither has run yet.

        This is purely additive telemetry -- it never affects what
        either method returns, so reading (or ignoring) it never
        changes existing behavior.
        """
        return self._last_stats

    # ----------------------------------------------------------------
    # Public dispatch entry point
    # ----------------------------------------------------------------
    def apply_gate(
        self,
        state: StateVector,
        gate: Union[str, Gate],
        targets: Sequence[int],
        theta: Optional[float] = None,
        *,
        validate: bool = True,
    ) -> StateVector:
        """Applies a gate to ``state``, auto-dispatching by gate arity.

        Resolves ``gate`` (a name such as ``"H"``/``"CNOT"``/``"RX"``,
        or an already-built :class:`Gate` instance) and routes the call
        to :meth:`apply_single_qubit_gate`, :meth:`apply_two_qubit_gate`,
        or :meth:`apply_three_qubit_gate` based on how many qubits the
        resolved gate acts on.

        Args:
            state: The :class:`StateVector` to mutate in place.
            gate: Either a gate name/alias understood by
                ``simulator.gates.get_gate`` (e.g. ``"H"``, ``"cnot"``,
                ``"Toffoli"``, ``"RX"``), or a pre-built :class:`Gate`
                instance (e.g. ``gates.RX(math.pi / 2)``).
            targets: Target qubit indices, in the order required by the
                gate's local matrix convention (see module docs on
                each ``apply_*`` method for the exact control/target
                ordering of each gate).
            theta: Rotation/phase angle in radians. Required (and only
                used) when ``gate`` is a string naming a parameterized
                gate (``RX``, ``RY``, ``RZ``, ``PHASE``/``P``/``U1``).
                Ignored when ``gate`` is already a :class:`Gate`.
            validate: When ``True`` (default), verify the constructed
                operator is unitary before applying it. Disable only
                for trusted, performance-critical internal call sites.

        Returns:
            The same ``state`` instance, mutated in place, returned for
            convenient chaining (e.g. ``engine.apply_gate(...).probabilities()``).

        Raises:
            TypeError: If ``state`` is not a :class:`StateVector`.
            ValueError: If ``gate`` is an unrecognized name, or a
                parameterized gate is requested without ``theta``
                (raised by ``simulator.gates.get_gate``).
            UnsupportedGateArityError: If the resolved gate does not
                act on 1, 2, or 3 qubits.
            InvalidQubitIndexError: If any target index is out of range.
            DuplicateTargetQubitError: If ``targets`` contains repeats.
            QubitCountMismatchError: If ``len(targets)`` does not match
                the gate's qubit arity.
        """
        self._validate_state_type(state)
        gate_obj = self._resolve_gate(gate, theta)
        self._log_step(
            f"Applying {gate_obj.symbol} gate to qubit(s) {list(targets)}..."
        )
        start_time = time.perf_counter()

        try:
            if gate_obj.symbol in ("M", "MEASURE") or gate_obj.name.upper() in ("MEASURE", "MEASUREMENT", "M"):
                from simulator.measurement import measure_qubit
                self.validate_targets(targets, state.num_qubits, expected_count=gate_obj.num_qubits)
                for target in targets:
                    measure_qubit(state, target)
                result = state
            else:
                method_name = _ARITY_DISPATCH.get(gate_obj.num_qubits)
            if method_name is not None:
                # Named, arity-specific convenience method (unchanged
                # routing/behavior for the currently-defined 1-, 2-, and
                # 3-qubit gates).
                dispatched = getattr(self, method_name)
                result = dispatched(state, gate_obj, targets, validate=validate)
            else:
                # Generic path: any gate arity not covered by a
                # dedicated method above is handled the same way --
                # `expand_gate` already builds a full-register operator
                # for an arbitrary qubit count, so no per-arity code is
                # needed here. This is what lets a future 4-qubit gate
                # (up to `self.max_qubits`) "just work".
                if gate_obj.num_qubits > self.max_qubits:
                    raise UnsupportedGateArityError(
                        f"Gate '{gate_obj.name}' acts on "
                        f"{gate_obj.num_qubits} qubit(s), which exceeds "
                        f"this engine's max_qubits={self.max_qubits}."
                    )
                result = self._apply_expanded_gate(
                    state, gate_obj, targets, gate_obj.num_qubits, validate=validate
                )
        finally:
            elapsed = time.perf_counter() - start_time

        self._last_stats = ExecutionStats(
            execution_time=elapsed, gates_executed=1, total_gates=1
        )
        self._log_step("Execution complete.")
        return result

    # ----------------------------------------------------------------
    # Batch execution
    # ----------------------------------------------------------------
    def apply_operations(
        self,
        state: StateVector,
        operations: Iterable[Any],
        *,
        validate: bool = True,
        stop_on_error: bool = True,
    ) -> StateVector:
        """Executes an entire sequence of gate operations against ``state``.

        This is the efficient way to run a whole circuit: it drives the
        same :meth:`apply_gate` used for one-off calls, in order, over
        every operation in ``operations``, while collecting aggregate
        :class:`ExecutionStats` (available afterwards via
        :attr:`last_stats`) and giving every failure precise context
        (which operation, which gate, which qubits) via
        :class:`OperationExecutionError`.

        ``operations`` accepts any of the following per-item shapes, so
        it can be passed a live ``simulator.circuit.Circuit``'s
        ``.operations`` directly, without any adapter code:

            * An object exposing ``.gate_name`` (or ``.gate``) and
                ``.targets``, optionally ``.controls`` and ``.theta`` --
                this matches ``simulator.circuit.CircuitOperation``
                exactly.
            * A mapping with the equivalent keys, e.g.
                ``{"gate": "CNOT", "targets": [1], "controls": [0]}``.
            * A ``(gate, targets)``, ``(gate, targets, controls)``, or
                ``(gate, targets, controls, theta)`` tuple/list.

        For every operation, ``controls`` (if any) are prepended to
        ``targets`` before being forwarded to :meth:`apply_gate`, which
        matches the control-then-target ordering ``simulator.gates``
        uses for its fixed matrices (e.g. CNOT's ``[control, target]``).

        Args:
            state: The :class:`StateVector` to mutate in place. Must
                already have the right number of qubits for every
                operation in ``operations``.
            operations: An iterable of operations in any of the shapes
                described above, in the order they should be applied.
            validate: Forwarded to :meth:`apply_gate` for every
                operation -- verify unitarity before each application
                (default ``True``).
            stop_on_error: When ``True`` (default), raise
                :class:`OperationExecutionError` immediately on the
                first failing operation, leaving ``state`` mutated by
                every operation *before* the failure and unaffected by
                the failing one itself (state mutation is atomic per
                operation, since a validation failure happens before
                any amplitudes are touched). When ``False``, log the
                failure, skip that operation, and continue executing
                the rest of the batch; :attr:`last_stats` afterwards
                reports how many operations actually succeeded and the
                index of the *first* one that failed.

        Returns:
            The same ``state`` instance, mutated in place, for chaining.

        Raises:
            TypeError: If ``state`` is not a :class:`StateVector`, or an
                operation does not match any supported shape.
            OperationExecutionError: If ``stop_on_error`` is ``True``
                (default) and any operation fails; wraps the original
                exception with gate/qubit/operation-index context.

        Example:
            >>> engine = GateEngine()
            >>> state = StateVector(2)
            >>> engine.apply_operations(
            ...     state, [("H", [0]), ("CNOT", [1], [0])]
            ... )  # doctest: +SKIP
            >>> engine.last_stats.gates_executed  # doctest: +SKIP
            2
        """
        self._validate_state_type(state)
        pending_operations: List[Any] = list(operations)
        total = len(pending_operations)
        gates_executed = 0
        failed_index: Optional[int] = None

        self._log_step(f"Executing batch of {total} operation(s)...")
        start_time = time.perf_counter()

        for index, raw_operation in enumerate(pending_operations):
            gate_name, op_targets, op_controls, theta = self._extract_operation(
                raw_operation
            )
            full_targets = [*op_controls, *op_targets]

            try:
                self.apply_gate(
                    state, gate_name, full_targets, theta, validate=validate
                )
                gates_executed += 1
            except Exception as exc:  # noqa: BLE001 - re-raised with context below
                failed_index = index
                if stop_on_error:
                    elapsed = time.perf_counter() - start_time
                    self._last_stats = ExecutionStats(
                        execution_time=elapsed,
                        gates_executed=gates_executed,
                        total_gates=total,
                        failed_operation_index=failed_index,
                    )
                    raise OperationExecutionError(
                        gate_name=str(gate_name),
                        qubits=full_targets,
                        operation_index=index,
                        original_exception=exc,
                    ) from exc
                logger.warning(
                    "Operation #%d (gate=%r, qubits=%s) failed and was "
                    "skipped (stop_on_error=False): %s",
                    index,
                    gate_name,
                    full_targets,
                    exc,
                )

        elapsed = time.perf_counter() - start_time
        self._last_stats = ExecutionStats(
            execution_time=elapsed,
            gates_executed=gates_executed,
            total_gates=total,
            failed_operation_index=failed_index,
        )
        self._log_step(
            f"Execution complete. {gates_executed}/{total} gate(s) applied "
            f"in {elapsed * 1000:.3f} ms."
        )
        return state

    @staticmethod
    def _extract_operation(
        operation: Any,
    ) -> Tuple[Union[str, Gate], Sequence[int], Sequence[int], Optional[float]]:
        """Normalizes one batch item into ``(gate, targets, controls, theta)``.

        Accepts the same three shapes documented on
        :meth:`apply_operations`: an object with ``.gate_name``/``.gate``
        and ``.targets`` (matching
        ``simulator.circuit.CircuitOperation``), a mapping with the
        equivalent keys, or a ``(gate, targets[, controls[, theta]])``
        tuple/list.

        Args:
            operation: A single batch item in any supported shape.

        Returns:
            A ``(gate, targets, controls, theta)`` tuple. ``controls``
            is always a (possibly empty) sequence; ``theta`` is
            ``None`` when the operation has no angle parameter.

        Raises:
            TypeError: If ``operation`` does not match any supported
                shape.
        """
        if isinstance(operation, _MappingABC):
            gate = operation.get("gate_name", operation.get("gate"))
            if gate is None or "targets" not in operation:
                raise TypeError(
                    "Operation mapping must contain 'gate'/'gate_name' "
                    f"and 'targets' keys, got {operation!r}."
                )
            return (
                gate,
                list(operation["targets"]),
                list(operation.get("controls") or []),
                operation.get("theta"),
            )

        # Object-with-attributes shape (e.g. `circuit.CircuitOperation`).
        gate = getattr(operation, "gate_name", None)
        if gate is None:
            gate = getattr(operation, "gate", None)
        if gate is not None and hasattr(operation, "targets"):
            return (
                gate,
                list(operation.targets),
                list(getattr(operation, "controls", None) or []),
                getattr(operation, "theta", None),
            )

        if isinstance(operation, (tuple, list)):
            if len(operation) < 2:
                raise TypeError(
                    "Operation tuple/list must contain at least "
                    f"(gate, targets), got {operation!r}."
                )
            gate, op_targets = operation[0], list(operation[1])
            op_controls = (
                list(operation[2]) if len(operation) > 2 and operation[2] else []
            )
            theta = operation[3] if len(operation) > 3 else None
            return gate, op_targets, op_controls, theta

        raise TypeError(
            "Unrecognized operation shape: expected an object with "
            "'.gate_name'/'.gate' and '.targets', a mapping, or a "
            f"tuple/list, got {type(operation).__name__} ({operation!r})."
        )

    # ----------------------------------------------------------------
    # Arity-specific application methods
    # ----------------------------------------------------------------
    def apply_single_qubit_gate(
        self,
        state: StateVector,
        gate: Union[str, Gate],
        targets: Sequence[int],
        theta: Optional[float] = None,
        *,
        validate: bool = True,
    ) -> StateVector:
        """Applies a single-qubit gate (I, X, Y, Z, H, S, SDG, T, TDG,
        RX, RY, RZ, PHASE, ...) to one qubit of ``state``.

        Args:
            state: The :class:`StateVector` to mutate in place.
            gate: Gate name/alias or a pre-built :class:`Gate`.
            targets: A length-1 sequence containing the target qubit
                index, e.g. ``[2]``.
            theta: Rotation angle in radians (only used when ``gate``
                is a parameterized gate name).
            validate: Verify unitarity before applying (default ``True``).

        Returns:
            The mutated ``state``, for chaining.

        Raises:
            QubitCountMismatchError: If ``targets`` does not contain
                exactly one index.
            InvalidQubitIndexError: If the target index is out of range.
        """
        gate_obj = self._resolve_gate(gate, theta)
        return self._apply_expanded_gate(state, gate_obj, targets, 1, validate=validate)

    def apply_two_qubit_gate(
        self,
        state: StateVector,
        gate: Union[str, Gate],
        targets: Sequence[int],
        *,
        validate: bool = True,
    ) -> StateVector:
        """Applies a two-qubit gate (CNOT, CZ, SWAP) to ``state``.

        Target ordering conventions (must match ``simulator.gates``'
        fixed local matrices):

            * ``CNOT``: ``targets = [control, target]``.
            * ``CZ``:   ``targets = [qubit_a, qubit_b]`` (symmetric).
            * ``SWAP``: ``targets = [qubit_a, qubit_b]`` (symmetric).

        Args:
            state: The :class:`StateVector` to mutate in place.
            gate: Gate name/alias (e.g. ``"CNOT"``) or a pre-built
                :class:`Gate` with ``num_qubits == 2``.
            targets: A length-2 sequence of distinct target qubit
                indices, in the order described above.
            validate: Verify unitarity before applying (default ``True``).

        Returns:
            The mutated ``state``, for chaining.

        Raises:
            QubitCountMismatchError: If ``targets`` does not contain
                exactly two indices.
            InvalidQubitIndexError: If a target index is out of range.
            DuplicateTargetQubitError: If both indices are the same.
        """
        gate_obj = self._resolve_gate(gate, theta=None)
        return self._apply_expanded_gate(state, gate_obj, targets, 2, validate=validate)

    def apply_three_qubit_gate(
        self,
        state: StateVector,
        gate: Union[str, Gate],
        targets: Sequence[int],
        *,
        validate: bool = True,
    ) -> StateVector:
        """Applies a three-qubit gate (CCX / Toffoli, CSWAP / Fredkin)
        to ``state``.

        Target ordering conventions (must match ``simulator.gates``'
        fixed local matrices):

            * ``CCX`` (Toffoli): ``targets = [control_1, control_2, target]``.
            * ``CSWAP`` (Fredkin): ``targets = [control, swap_a, swap_b]``.

        Args:
            state: The :class:`StateVector` to mutate in place.
            gate: Gate name/alias (e.g. ``"CCX"``) or a pre-built
                :class:`Gate` with ``num_qubits == 3``.
            targets: A length-3 sequence of distinct target qubit
                indices, in the order described above.
            validate: Verify unitarity before applying (default ``True``).

        Returns:
            The mutated ``state``, for chaining.

        Raises:
            QubitCountMismatchError: If ``targets`` does not contain
                exactly three indices.
            InvalidQubitIndexError: If a target index is out of range.
            DuplicateTargetQubitError: If any two indices coincide.
        """
        gate_obj = self._resolve_gate(gate, theta=None)
        return self._apply_expanded_gate(state, gate_obj, targets, 3, validate=validate)

    # ----------------------------------------------------------------
    # Shared execution helper (used by every apply_*_qubit_gate method
    # above and by apply_gate's generic N-qubit fallback -- keeping
    # the validate -> expand -> apply sequence in exactly one place).
    # ----------------------------------------------------------------
    def _apply_expanded_gate(
        self,
        state: StateVector,
        gate: Gate,
        targets: Sequence[int],
        expected_count: int,
        *,
        validate: bool = True,
    ) -> StateVector:
        """Validates targets, expands ``gate``, and applies it to ``state``.

        This is the single shared implementation behind
        :meth:`apply_single_qubit_gate`, :meth:`apply_two_qubit_gate`,
        :meth:`apply_three_qubit_gate`, and the generic N-qubit fallback
        in :meth:`apply_gate`. Consolidating it here means the
        validate -> expand -> apply sequence -- and any future
        optimization of that sequence -- exists in exactly one place.

        Args:
            state: The :class:`StateVector` to mutate in place.
            gate: The already-resolved :class:`Gate` to apply.
            targets: Target qubit indices, in the gate's local
                convention (e.g. ``[control, target]`` for CNOT).
            expected_count: Exact number of target qubits ``gate``
                requires (i.e. ``gate.num_qubits``).
            validate: Verify unitarity before applying (default ``True``).

        Returns:
            The mutated ``state``, for chaining.

        Raises:
            QubitCountMismatchError: If ``len(targets)`` does not equal
                ``expected_count``.
            InvalidQubitIndexError: If a target index is out of range.
            DuplicateTargetQubitError: If ``targets`` contains repeats.
            GateExpansionError: If the gate matrix cannot be expanded
                to the register's size (see :meth:`expand_gate`).
        """
        self.validate_targets(targets, state.num_qubits, expected_count=expected_count)
        full_matrix = self.expand_gate(gate.matrix, targets, state.num_qubits)
        # `target_qubits=range(state.num_qubits)` here is intentional,
        # not a bug: `full_matrix` has already been expanded (via
        # `expand_gate`) to act on the *entire* register, so it is
        # applied as a single whole-register unitary rather than a
        # k-qubit unitary restricted to `targets`.
        state.apply_unitary(
            full_matrix,
            target_qubits=list(range(state.num_qubits)),
            validate=validate,
        )
        return state

    # ----------------------------------------------------------------
    # Gate expansion
    # ----------------------------------------------------------------
    def expand_gate(
        self,
        gate_matrix: np.ndarray,
        target_qubits: Sequence[int],
        num_qubits: int,
    ) -> np.ndarray:
        """Expands a ``k``-qubit gate matrix into a full
        ``2**num_qubits x 2**num_qubits`` unitary acting on an
        ``num_qubits``-qubit register.

        Example:
            For a 3-qubit register with ``H`` targeting qubit 1::

                expand_gate(H, [1], 3) == I (x) H (x) I

        For non-adjacent or reordered targets (e.g. ``CNOT`` with
        control on qubit 2 and target on qubit 0 of a 3-qubit
        register), the expansion is performed by:

            1. Tensoring the gate with an identity over the remaining
               qubits, ``gate_matrix (x) I_rest``, which is correct
               *as if* the targets were qubits ``0..k-1`` in the order
               given.
            2. Conjugating that operator with a basis-permutation
               matrix (see :func:`_basis_permutation_matrix`) that
               maps the caller's actual qubit ordering onto that
               natural ``0..k-1`` ordering and back.

        Args:
            gate_matrix: A ``2**k x 2**k`` unitary matrix (``k`` = 1, 2,
                or 3 for this project's scope).
            target_qubits: The ``k`` qubit indices ``gate_matrix``
                should act on, in the order matching its local
                convention (e.g. ``[control, target]`` for CNOT).
            num_qubits: Total number of qubits in the register
                (``1 <= num_qubits <= self.max_qubits``).

        Returns:
            The expanded ``2**num_qubits x 2**num_qubits`` unitary
            matrix, ready to be applied to a full statevector via
            matrix multiplication.

        Raises:
            GateExpansionError: If ``gate_matrix`` is not square, its
                size is not a power of two, its qubit-count does not
                match ``len(target_qubits)``, or it is larger than the
                target register.
        """
        gate_matrix = np.asarray(gate_matrix, dtype=complex)
        self._validate_gate_matrix_shape(gate_matrix, target_qubits, num_qubits)

        k = int(np.log2(gate_matrix.shape[0]))
        remaining_qubits = [q for q in range(num_qubits) if q not in target_qubits]

        if remaining_qubits:
            identity_rest = _identity_matrix(2 ** len(remaining_qubits))
            natural_order_matrix = _utils_tensor_product(gate_matrix, identity_rest)
        else:
            # The gate already spans the whole register (k == num_qubits).
            natural_order_matrix = gate_matrix

        ordered_qubits = tuple(target_qubits) + tuple(remaining_qubits)
        permutation = _basis_permutation_matrix(ordered_qubits, num_qubits)

        # Conjugate the naturally-ordered operator back into the
        # register's real qubit ordering: full = P^T @ U_natural @ P.
        # `permutation` only ever contains real 0/1 entries (see
        # `_basis_permutation_matrix`), so its conjugate transpose is
        # just its transpose -- using `.T` (a view) instead of
        # `.conj().T` (which would allocate a fresh array) avoids an
        # unnecessary copy on every gate application.
        full_matrix = permutation.T @ natural_order_matrix @ permutation
        return full_matrix

    # ----------------------------------------------------------------
    # Validation
    # ----------------------------------------------------------------
    def validate_targets(
        self,
        target_qubits: Sequence[int],
        num_qubits: int,
        expected_count: Optional[int] = None,
    ) -> None:
        """Validates a sequence of target qubit indices.

        Checks (in order): each index is an integer, each index is in
        range ``[0, num_qubits)``, no index repeats, and -- if
        ``expected_count`` is given -- that exactly that many targets
        were supplied.

        Args:
            target_qubits: Candidate target qubit indices.
            num_qubits: Size of the register the targets must fit in.
            expected_count: If given, the exact number of targets
                required (e.g. ``1`` for a single-qubit gate, ``3`` for
                Toffoli). ``None`` skips this check.

        Raises:
            QubitCountMismatchError: If ``target_qubits`` is empty, or
                its length does not equal ``expected_count`` when given.
            TypeError: If any index is not an integer.
            InvalidQubitIndexError: If any index is out of range.
            DuplicateTargetQubitError: If any index repeats.
        """
        if not target_qubits:
            raise QubitCountMismatchError(
                "target_qubits must contain at least one qubit index."
            )

        if expected_count is not None and len(target_qubits) != expected_count:
            raise QubitCountMismatchError(
                f"Expected exactly {expected_count} target qubit(s), got "
                f"{len(target_qubits)}: {list(target_qubits)}."
            )

        seen: set = set()
        for index in target_qubits:
            if not isinstance(index, (int, np.integer)):
                raise TypeError(
                    f"Qubit index must be an integer, got "
                    f"{type(index).__name__} ({index!r})."
                )
            if not 0 <= index < num_qubits:
                raise InvalidQubitIndexError(
                    f"Qubit index {index} is out of range for a "
                    f"{num_qubits}-qubit register (valid range: 0 to "
                    f"{num_qubits - 1})."
                )
            if index in seen:
                raise DuplicateTargetQubitError(
                    f"Duplicate qubit index {index} in target_qubits "
                    f"{list(target_qubits)}; a gate cannot target the "
                    "same qubit twice."
                )
            seen.add(int(index))

    # ----------------------------------------------------------------
    # Tensor product (thin, documented wrapper around utils.tensor_product)
    # ----------------------------------------------------------------
    def tensor_product(self, *matrices: np.ndarray) -> np.ndarray:
        """Returns the Kronecker (tensor) product of two or more matrices.

        Thin wrapper around ``simulator.utils.tensor_product`` exposed
        directly on :class:`GateEngine` so gate-expansion logic (both
        inside and outside this class) has one obvious place to reach
        for tensor products, without duplicating the reduction logic.

        Args:
            *matrices: Two or more NumPy arrays to combine, left to
                right, via the Kronecker product.

        Returns:
            The combined matrix/vector.

        Raises:
            ValueError: If fewer than two arrays are supplied.
        """
        return _utils_tensor_product(*matrices)

    # ----------------------------------------------------------------
    # Internal helpers
    # ----------------------------------------------------------------
    @staticmethod
    def _validate_state_type(state: StateVector) -> None:
        """Raises ``TypeError`` if ``state`` is not a ``StateVector``."""
        if not isinstance(state, StateVector):
            raise TypeError(
                f"state must be a simulator.statevector.StateVector, "
                f"got {type(state).__name__}."
            )

    @staticmethod
    def _resolve_gate(gate: Union[str, Gate], theta: Optional[float]) -> Gate:
        """Resolves ``gate`` into a concrete :class:`Gate` instance.

        Args:
            gate: A gate name/alias (looked up via
                ``simulator.gates.get_gate``) or an existing
                :class:`Gate` instance (returned as-is).
            theta: Angle forwarded to ``get_gate`` when ``gate`` is a
                parameterized gate name. Ignored when ``gate`` is
                already a :class:`Gate`.

        Returns:
            The resolved :class:`Gate`.

        Raises:
            TypeError: If ``gate`` is neither a string nor a ``Gate``.
            ValueError: Propagated from ``get_gate`` for unknown gate
                names or a missing required ``theta``.
        """
        if isinstance(gate, Gate):
            return gate
        if isinstance(gate, str):
            return get_gate(gate, theta)
        raise TypeError(
            f"gate must be a str (gate name/alias) or a Gate instance, "
            f"got {type(gate).__name__}."
        )

    def _validate_gate_matrix_shape(
        self,
        gate_matrix: np.ndarray,
        target_qubits: Sequence[int],
        num_qubits: int,
    ) -> None:
        """Validates that ``gate_matrix`` is a well-formed square,
        power-of-two-sized matrix whose qubit count matches
        ``target_qubits``, and that it fits within ``num_qubits``.

        Raises:
            GateExpansionError: On any shape/size mismatch.
        """
        if gate_matrix.ndim != 2 or gate_matrix.shape[0] != gate_matrix.shape[1]:
            raise GateExpansionError(
                f"Gate matrix must be square, got shape {gate_matrix.shape}."
            )
        if not is_power_of_two(gate_matrix.shape[0]):
            raise GateExpansionError(
                f"Gate matrix dimension {gate_matrix.shape[0]} is not a "
                "power of two."
            )

        k = int(np.log2(gate_matrix.shape[0]))
        if k != len(target_qubits):
            raise QubitCountMismatchError(
                f"Gate matrix acts on {k} qubit(s) but {len(target_qubits)} "
                f"target(s) were supplied: {list(target_qubits)}."
            )
        if num_qubits > self.max_qubits:
            raise GateExpansionError(
                f"Register size {num_qubits} exceeds this engine's "
                f"max_qubits={self.max_qubits}."
            )
        if k > num_qubits:
            raise GateExpansionError(
                f"Gate acts on {k} qubit(s), which will not fit in a "
                f"{num_qubits}-qubit register."
            )


__all__ = [
    "GateEngine",
    "GateEngineError",
    "InvalidQubitIndexError",
    "DuplicateTargetQubitError",
    "QubitCountMismatchError",
    "GateExpansionError",
    "UnsupportedGateArityError",
    "OperationExecutionError",
    "ExecutionStats",
    "MAX_SUPPORTED_QUBITS",
]
