"""optimizer.py

Circuit optimization layer for QuantumSim.

This module *transforms* circuit descriptions produced by ``circuit.py``
into behaviourally-equivalent, smaller/shallower circuit descriptions.
It never simulates anything and never redefines a gate:

    * ``gates.py``        -- gate *definitions* (matrices + metadata).
    * ``gate_engine.py``  -- gate *execution* against a ``StateVector``.
    * ``circuit.py``      -- a stateless *description* of a sequence of
                              gate applications.
    * ``validator.py``    -- circuit *validation* (structural rules).
    * ``metrics.py``      -- circuit *measurement/reporting*.
    * ``optimizer.py``    -- (this module) circuit *rewriting*: turns
                              one valid ``Circuit`` into another valid,
                              behaviourally-equivalent ``Circuit`` with
                              (ideally) fewer gates and/or less depth.

Design philosophy
------------------
Every rewrite implemented here is a *provable* rewrite: it is only
applied when the algebra guarantees the resulting circuit implements
the exact same unitary (or the same unitary up to an unobservable
global phase, which is called out explicitly wherever it matters). No
statistical, heuristic, or "probably fine" transformation is included.
When correctness cannot be guaranteed for a rule, the rule is left out
rather than shipped as "best effort" -- see the module-level docstring
sections in the accompanying design notes for the safety argument
behind every individual pass.

The optimizer never touches the original ``Circuit`` it is given: it
always works on an independent copy (`Circuit.copy`) and hands back a
brand new, freshly-validated `Circuit` inside an `OptimizationResult`.

Typical usage example:

    from simulator.circuit import Circuit
    from simulator.optimizer import CircuitOptimizer

    circuit = Circuit(2)
    circuit.x(0)
    circuit.x(0)
    circuit.h(1)

    optimizer = CircuitOptimizer()
    result = optimizer.optimize(circuit)

    print(result.statistics.gates_removed)   # 2
    print(result.circuit.gate_count)         # 1
    print(circuit.gate_count)                # 3 (untouched)
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from simulator.circuit import Circuit, CircuitOperation
from simulator.gates import (
    ALIASES,
    PARAMETERIZED_ALIASES,
    PARAMETERIZED_GATE_BUILDERS,
)
from simulator.validator import validate_circuit

__all__ = [
    "OptimizerError",
    "InvalidOptimizationInputError",
    "OptimizationError",
    "OptimizationStats",
    "OptimizationResult",
    "CircuitOptimizer",
    "SCHEMA_VERSION",
]

logger = logging.getLogger(__name__)

#: Serialization schema version for `OptimizationStats.to_dict` /
#: `OptimizationResult.to_dict`. Bump if the JSON shape ever changes.
SCHEMA_VERSION: int = 1

#: Centralized numerical tolerance used by every optimization rule in
#: this module (identity detection, inverse cancellation, rotation
#: combination). A single named constant keeps every rule's notion of
#: "close enough to zero" consistent, and makes it trivial to audit or
#: tune in one place.
DEFAULT_TOLERANCE: float = 1e-9

#: Canonical gate keys (as resolved by `_canonical_gate_key`, mirroring
#: `simulator.gates.get_gate`'s own alias-resolution tables so this
#: module never re-implements gate lookup) that are self-inverse, i.e.
#: applying the gate twice to the *same* qubits in the *same* roles is
#: mathematically guaranteed to be the identity operation (U @ U == I).
#: This is a basic linear-algebra fact about each of these fixed,
#: parameter-free gates -- it is a *property* of the gates, not a
#: reimplementation of their matrices:
#:
#:   * X, Y, Z, H are all Hermitian *and* unitary single-qubit gates,
#:     and any matrix that is both Hermitian and unitary squares to I.
#:   * CNOT, CZ, SWAP, CCX (Toffoli), and CSWAP (Fredkin) are all
#:     classical permutation matrices of order 2 (every one of them
#:     simply swaps a pair of computational basis states and fixes the
#:     rest), and every order-2 permutation matrix squares to I.
SELF_INVERSE_GATE_KEYS: frozenset[str] = frozenset(
    {"X", "Y", "Z", "H", "CNOT", "CZ", "SWAP", "CCX", "CSWAP"}
)

#: Canonical keys of the single-qubit rotation gates this module knows
#: how to safely combine/cancel. `PHASE` is intentionally excluded from
#: rotation *combination* here (it is handled separately by identity
#: removal, see `_is_zero_phase_angle`) because, unlike RX/RY/RZ, two
#: PHASE gates *do* combine additively without any global-phase caveat
#: -- but to keep the rule set minimal and conservative this module
#: only combines the three rotation axes explicitly requested.
_ROTATION_GATE_KEYS: frozenset[str] = frozenset({"RX", "RY", "RZ"})

#: A private sentinel object (never equal to anything else, including
#: another sentinel instance) used internally by the merge helpers to
#: mean "these two operations cancel out to nothing", as distinct from
#: returning `None` ("no rule applies, leave both alone") or a real
#: `CircuitOperation` ("these two combine into this new operation").
_CANCEL = object()


# ==========================================================================
# Exceptions
# ==========================================================================
class OptimizerError(Exception):
    """Base class for all errors raised by :mod:`optimizer`."""


class InvalidOptimizationInputError(OptimizerError):
    """Raised when :meth:`CircuitOptimizer.optimize` (or a related
    method) is given input that cannot be optimized: not a `Circuit`,
    an unsupported configuration, or a circuit containing a parameter
    value (``NaN``, infinity, or a non-numeric type) that cannot be
    reasoned about safely.
    """


class OptimizationError(OptimizerError):
    """Raised when an optimization pass produces a circuit that fails
    validation, or otherwise cannot guarantee it preserved the input
    circuit's behaviour.

    This is the "we would rather fail loudly than silently hand back a
    broken circuit" exception -- see :meth:`CircuitOptimizer.optimize`.
    """


# ==========================================================================
# Canonical gate-key resolution
# ==========================================================================
def _canonical_gate_key(gate_name: str) -> str:
    """Resolves ``gate_name`` to the canonical key used by `gates.py`.

    Reuses `gates.py`'s own alias tables (`ALIASES`,
    `PARAMETERIZED_ALIASES`, `PARAMETERIZED_GATE_BUILDERS`) instead of
    re-implementing gate-name resolution, so ``"cx"``, ``"CX"``, and
    ``"CNOT"`` are all recognized as the same gate for optimization
    purposes, exactly as `simulator.gates.get_gate` would resolve them.

    Args:
        gate_name: Raw gate name/alias as stored on a
            `CircuitOperation`.

    Returns:
        The canonical key (e.g. ``"CNOT"``, ``"RX"``). For a gate name
        this module (and `gates.py`) does not recognize, the
        upper-cased, stripped input is returned unchanged -- such keys
        will simply never match any known rule below, which is exactly
        the desired "leave unknown gates unchanged" behavior.
    """
    key = gate_name.strip().upper()
    parameterized_key = PARAMETERIZED_ALIASES.get(key, key)
    if parameterized_key in PARAMETERIZED_GATE_BUILDERS:
        return parameterized_key
    return ALIASES.get(key, key)


# ==========================================================================
# Numerical helpers
# ==========================================================================
def _coerce_theta(theta: Any, *, context: str) -> Optional[float]:
    """Validates and normalizes a gate parameter to a plain `float`.

    Args:
        theta: A rotation/phase angle -- an ``int``, ``float``, NumPy
            numeric scalar, or ``None``.
        context: Short human-readable description of where this value
            came from, used only to build error messages.

    Returns:
        ``None`` if ``theta`` is ``None``; otherwise ``theta`` coerced
        to a plain Python ``float``.

    Raises:
        InvalidOptimizationInputError: If ``theta`` is not ``None`` and
            not a real number, or is ``NaN``/infinite.
    """
    if theta is None:
        return None
    try:
        value = float(theta)
    except (TypeError, ValueError) as exc:
        raise InvalidOptimizationInputError(
            f"{context}: theta must be a real number, got {theta!r}."
        ) from exc
    if math.isnan(value) or math.isinf(value):
        raise InvalidOptimizationInputError(
            f"{context}: theta must be finite, got {value!r}."
        )
    return value


def _is_zero_angle(theta: float, tolerance: float) -> bool:
    """Checks whether a rotation angle is close enough to zero to make
    an `RX`/`RY`/`RZ` gate the identity.

    Deliberately *not* reduced modulo ``2*pi`` first: for RX/RY/RZ,
    ``RX(2*pi)`` (for example) equals ``-I``, not ``I`` -- it differs
    from the identity by an unobservable global phase, but this module
    only removes gates that are *exactly* the identity matrix (not
    merely "the identity up to global phase"), so only angles close to
    a true zero are treated as no-ops here. This is intentionally the
    conservative choice: it under-optimizes rather than risks an
    incorrect rewrite.

    Args:
        theta: Rotation angle in radians.
        tolerance: Absolute tolerance.

    Returns:
        ``True`` if ``abs(theta) < tolerance``.
    """
    return abs(theta) < tolerance


def _is_zero_phase_angle(theta: float, tolerance: float) -> bool:
    """Checks whether a `PHASE` angle is equivalent to the identity.

    Unlike RX/RY/RZ, `PHASE(theta)` (matrix ``diag(1, e^{i*theta})``)
    genuinely *is* exactly the identity whenever ``theta`` is a
    multiple of ``2*pi`` -- there is no global-phase subtlety, since
    the ``|0>`` amplitude is always fixed at exactly ``1``. It is
    therefore safe (and more thorough) to reduce modulo ``2*pi`` here.

    Args:
        theta: Phase angle in radians.
        tolerance: Absolute tolerance.

    Returns:
        ``True`` if ``theta`` is within ``tolerance`` of a multiple of
        ``2*pi``.
    """
    wrapped = math.remainder(theta, 2.0 * math.pi)
    return abs(wrapped) < tolerance


# ==========================================================================
# Dataclasses
# ==========================================================================
@dataclass(frozen=True)
class OptimizationStats:
    """Immutable summary of a single `CircuitOptimizer.optimize` run.

    Attributes:
        original_gate_count: Number of operations in the input circuit.
        optimized_gate_count: Number of operations in the output
            circuit.
        gates_removed: Number of operations eliminated by identity
            removal and inverse cancellation combined.
        gates_combined: Number of rotation pairs merged into a single
            rotation by the gate-combination pass.
        gates_reordered: Number of operations whose position changed
            due to the (optional, disabled-by-default) reordering
            pass.
        original_depth: `Circuit.circuit_depth` of the input circuit.
        optimized_depth: `Circuit.circuit_depth` of the output circuit.
        depth_reduction: ``original_depth - optimized_depth``.
        gate_reduction_percentage: Percentage of gates removed,
            relative to `original_gate_count` (``0.0`` for an empty
            input circuit).
        depth_reduction_percentage: Percentage depth reduction,
            relative to `original_depth` (``0.0`` for an empty input
            circuit).
        passes_applied: Names of passes that made at least one change,
            in the order they first took effect, one entry per pass
            *invocation* (a pass that fires on three fixed-point
            iterations appears three times).
    """

    original_gate_count: int
    optimized_gate_count: int
    gates_removed: int
    gates_combined: int
    gates_reordered: int
    original_depth: int
    optimized_depth: int
    depth_reduction: int
    gate_reduction_percentage: float
    depth_reduction_percentage: float
    passes_applied: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Serializes these statistics to a JSON-friendly dict.

        Returns:
            A plain dict with only ``str``/``int``/``float``/``list``
            values -- safe to pass directly to `json.dumps`, and to
            hand to the React frontend as-is.
        """
        return {
            "schema_version": SCHEMA_VERSION,
            "original_gate_count": self.original_gate_count,
            "optimized_gate_count": self.optimized_gate_count,
            "gates_removed": self.gates_removed,
            "gates_combined": self.gates_combined,
            "gates_reordered": self.gates_reordered,
            "original_depth": self.original_depth,
            "optimized_depth": self.optimized_depth,
            "depth_reduction": self.depth_reduction,
            "gate_reduction_percentage": self.gate_reduction_percentage,
            "depth_reduction_percentage": self.depth_reduction_percentage,
            "passes_applied": list(self.passes_applied),
        }

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        """Serializes these statistics to a JSON string.

        Args:
            indent: Indentation passed to `json.dumps`; ``None`` for
                compact output.

        Returns:
            A JSON string, see `to_dict`.
        """
        return json.dumps(self.to_dict(), indent=indent)


@dataclass(frozen=True)
class OptimizationResult:
    """Immutable result of a single `CircuitOptimizer.optimize` call.

    Attributes:
        circuit: The optimized `Circuit`. Always a *new* circuit
            object, independent of whatever circuit was passed in.
        statistics: The `OptimizationStats` describing this run.
        changed: ``True`` if the optimized circuit differs from the
            input circuit in any way (gate count, gate order, or any
            operation's parameters).
        passes_applied: Same as `OptimizationStats.passes_applied`,
            duplicated here for convenient access without going
            through `statistics`.
    """

    circuit: Circuit
    statistics: OptimizationStats
    changed: bool
    passes_applied: tuple[str, ...] = field(default_factory=tuple)

    def summary(self) -> dict[str, Any]:
        """Builds a JSON-friendly optimization report.

        Returns:
            A dict with the fields described in the module's frontend
            compatibility notes: ``original_gate_count``,
            ``optimized_gate_count``, ``gates_removed``,
            ``depth_reduction``, ``passes_applied``, plus the full
            statistics payload for consumers that want more detail.
        """
        stats_dict = self.statistics.to_dict()
        return {
            "schema_version": SCHEMA_VERSION,
            "changed": self.changed,
            "original_gate_count": stats_dict["original_gate_count"],
            "optimized_gate_count": stats_dict["optimized_gate_count"],
            "gates_removed": stats_dict["gates_removed"],
            "gates_combined": stats_dict["gates_combined"],
            "gates_reordered": stats_dict["gates_reordered"],
            "original_depth": stats_dict["original_depth"],
            "optimized_depth": stats_dict["optimized_depth"],
            "depth_reduction": stats_dict["depth_reduction"],
            "gate_reduction_percentage": stats_dict["gate_reduction_percentage"],
            "depth_reduction_percentage": stats_dict["depth_reduction_percentage"],
            "passes_applied": list(self.passes_applied),
        }

    def to_dict(self) -> dict[str, Any]:
        """Serializes the full result (including the optimized circuit)
        to a JSON-friendly dict.

        Returns:
            A dict with keys ``circuit`` (see `Circuit.to_dict`) and
            ``statistics``/``changed``/``passes_applied`` (see
            `summary`).
        """
        payload = self.summary()
        payload["circuit"] = self.circuit.to_dict()
        return payload

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        """Serializes the full result to a JSON string.

        Args:
            indent: Indentation passed to `json.dumps`; ``None`` for
                compact output.

        Returns:
            A JSON string, see `to_dict`.
        """
        return json.dumps(self.to_dict(), indent=indent)


# ==========================================================================
# Pass result bookkeeping
# ==========================================================================
@dataclass
class _PassOutcome:
    """Mutable bookkeeping for a single pass invocation (internal)."""

    operations: list[CircuitOperation]
    changed: bool
    count: int  # gates removed / combined / reordered, depending on pass


# ==========================================================================
# CircuitOptimizer
# ==========================================================================
class CircuitOptimizer:
    """Applies conservative, correctness-preserving rewrites to a
    `Circuit`.

    Every enabled pass is applied once per iteration, in the fixed
    order identity-removal -> inverse-cancellation -> gate-combination
    -> (optional) reordering, and iteration repeats until either no
    pass makes a change or `max_passes` is reached (see `optimize`),
    guaranteeing termination.

    Attributes:
        enable_identity_removal: Whether to strip gates that are
            provably the identity (see `_remove_identity_gates`).
        enable_cancellation: Whether to cancel adjacent (in the
            per-qubit sense; see `_scan_and_merge`) self-inverse gate
            pairs (see `_cancel_inverse_gates`).
        enable_gate_combination: Whether to merge adjacent same-axis
            rotations into a single rotation (see `_combine_rotations`).
        enable_reordering: Whether to run the ASAP-scheduling
            reordering pass (see `_reorder_independent_gates`).
            Disabled by default, as recommended by the project spec,
            because -- while the implementation here *is* provably
            safe (see that method's docstring) -- reordering the
            stored operation list changes what `Circuit.to_ascii` and
            `Circuit.export_python` show the user, which is a visible,
            surprising side effect independent of correctness.
        max_passes: Hard cap on fixed-point iterations, to guarantee
            `optimize` always terminates.
        tolerance: Centralized numerical tolerance forwarded to every
            rule (see `DEFAULT_TOLERANCE`).
    """

    def __init__(
        self,
        *,
        enable_cancellation: bool = True,
        enable_identity_removal: bool = True,
        enable_gate_combination: bool = True,
        enable_reordering: bool = False,
        max_passes: int = 10,
        tolerance: float = DEFAULT_TOLERANCE,
    ) -> None:
        """Initializes and validates the optimizer's configuration.

        Args:
            enable_cancellation: Enable inverse-gate cancellation.
            enable_identity_removal: Enable identity-gate removal.
            enable_gate_combination: Enable rotation combination.
            enable_reordering: Enable the (conservative) reordering
                pass. Off by default.
            max_passes: Maximum number of fixed-point iterations.
                Must be a positive integer.
            tolerance: Absolute numerical tolerance used for all
                zero-angle / identity comparisons. Must be a
                non-negative, finite number.

        Raises:
            InvalidOptimizationInputError: If any flag is not a
                `bool`, `max_passes` is not a positive `int`, or
                `tolerance` is negative, `NaN`, or infinite.
        """
        for flag_name, flag_value in (
            ("enable_cancellation", enable_cancellation),
            ("enable_identity_removal", enable_identity_removal),
            ("enable_gate_combination", enable_gate_combination),
            ("enable_reordering", enable_reordering),
        ):
            if not isinstance(flag_value, bool):
                raise InvalidOptimizationInputError(
                    f"{flag_name} must be a bool, got "
                    f"{type(flag_value).__name__}."
                )
        if not isinstance(max_passes, int) or isinstance(max_passes, bool):
            raise InvalidOptimizationInputError(
                f"max_passes must be an int, got {type(max_passes).__name__}."
            )
        if max_passes < 1:
            raise InvalidOptimizationInputError(
                f"max_passes must be >= 1, got {max_passes}."
            )
        if (
            not isinstance(tolerance, (int, float))
            or isinstance(tolerance, bool)
            or math.isnan(tolerance)
            or math.isinf(tolerance)
            or tolerance < 0
        ):
            raise InvalidOptimizationInputError(
                f"tolerance must be a finite, non-negative number, got "
                f"{tolerance!r}."
            )

        self.enable_cancellation = enable_cancellation
        self.enable_identity_removal = enable_identity_removal
        self.enable_gate_combination = enable_gate_combination
        self.enable_reordering = enable_reordering
        self.max_passes = max_passes
        self.tolerance = float(tolerance)

        logger.debug(
            "Initialized CircuitOptimizer(identity_removal=%s, "
            "cancellation=%s, gate_combination=%s, reordering=%s, "
            "max_passes=%d, tolerance=%g)",
            enable_identity_removal,
            enable_cancellation,
            enable_gate_combination,
            enable_reordering,
            max_passes,
            tolerance,
        )

    # ----------------------------------------------------------------
    # Public API
    # ----------------------------------------------------------------
    def optimize(self, circuit: Circuit) -> OptimizationResult:
        """Optimizes ``circuit``, returning a new, independent circuit.

        The input circuit is never modified. This method:

        1. Validates ``circuit`` (type, and every parameter value).
        2. Copies it (`Circuit.copy`) and repeatedly applies every
           enabled pass, in a fixed order, until a full iteration
           makes no change or `max_passes` is reached.
        3. Rebuilds a brand-new `Circuit` from the resulting
           operations (so the result goes through `Circuit`'s own
           `add_gate` validation exactly like any hand-built circuit
           would).
        4. Validates the rebuilt circuit with `validator.validate_circuit`
           and raises `OptimizationError` if it is somehow invalid,
           rather than ever returning a broken circuit.

        Args:
            circuit: The circuit to optimize. Left completely
                unmodified.

        Returns:
            An `OptimizationResult` wrapping the optimized circuit and
            statistics describing what changed.

        Raises:
            InvalidOptimizationInputError: If ``circuit`` is not a
                `Circuit`, or contains a non-finite parameter value.
            OptimizationError: If, after all enabled passes, the
                resulting circuit fails validation. This should never
                happen for a valid input circuit -- if it does, it
                indicates a bug in one of this module's rewrite rules,
                not a problem with the input.
        """
        if not isinstance(circuit, Circuit):
            raise InvalidOptimizationInputError(
                f"optimize() expects a Circuit, got {type(circuit).__name__}."
            )

        original_operations = list(circuit.operations)
        for op in original_operations:
            _coerce_theta(
                op.theta,
                context=f"Operation '{op.gate_name}' at step {op.step}",
            )

        original_gate_count = circuit.gate_count
        original_depth = circuit.circuit_depth

        operations = original_operations
        passes_applied: list[str] = []
        gates_removed = 0
        gates_combined = 0
        gates_reordered = 0

        for iteration in range(1, self.max_passes + 1):
            iteration_changed = False

            if self.enable_identity_removal:
                outcome = self._remove_identity_gates(operations)
                operations = outcome.operations
                if outcome.changed:
                    gates_removed += outcome.count
                    passes_applied.append("identity_removal")
                    iteration_changed = True

            if self.enable_cancellation:
                outcome = self._cancel_inverse_gates(operations)
                operations = outcome.operations
                if outcome.changed:
                    gates_removed += outcome.count
                    passes_applied.append("inverse_cancellation")
                    iteration_changed = True

            if self.enable_gate_combination:
                outcome = self._combine_rotations(operations)
                operations = outcome.operations
                if outcome.changed:
                    gates_combined += outcome.count
                    passes_applied.append("gate_combination")
                    iteration_changed = True

            if self.enable_reordering:
                outcome = self._reorder_independent_gates(operations)
                operations = outcome.operations
                if outcome.changed:
                    gates_reordered += outcome.count
                    passes_applied.append("reordering")
                    iteration_changed = True

            logger.debug("Optimization pass %d completed.", iteration)

            if not iteration_changed:
                break
        else:
            logger.debug(
                "Reached max_passes=%d without reaching a fixed point.",
                self.max_passes,
            )

        optimized_circuit = self._rebuild_circuit(circuit.num_qubits, operations)
        self._validate_optimized_circuit(optimized_circuit)

        optimized_gate_count = optimized_circuit.gate_count
        optimized_depth = optimized_circuit.circuit_depth
        depth_reduction = original_depth - optimized_depth

        stats = OptimizationStats(
            original_gate_count=original_gate_count,
            optimized_gate_count=optimized_gate_count,
            gates_removed=gates_removed,
            gates_combined=gates_combined,
            gates_reordered=gates_reordered,
            original_depth=original_depth,
            optimized_depth=optimized_depth,
            depth_reduction=depth_reduction,
            gate_reduction_percentage=_percentage(
                original_gate_count - optimized_gate_count, original_gate_count
            ),
            depth_reduction_percentage=_percentage(
                depth_reduction, original_depth
            ),
            passes_applied=tuple(passes_applied),
        )

        changed = (
            optimized_gate_count != original_gate_count
            or tuple(
                (op.gate_name, op.targets, op.controls, op.theta)
                for op in optimized_circuit.operations
            )
            != tuple(
                (op.gate_name, op.targets, op.controls, op.theta)
                for op in original_operations
            )
        )

        logger.debug(
            "Optimization complete: %d -> %d gate(s), %d -> %d depth, "
            "%d pass invocation(s) applied.",
            original_gate_count,
            optimized_gate_count,
            original_depth,
            optimized_depth,
            len(passes_applied),
        )

        return OptimizationResult(
            circuit=optimized_circuit,
            statistics=stats,
            changed=changed,
            passes_applied=tuple(passes_applied),
        )

    def optimize_in_place(self, circuit: Circuit) -> OptimizationResult:
        """Optimizes ``circuit`` and overwrites its contents in place.

        Provided for callers that hold a single long-lived `Circuit`
        reference (e.g. a UI-bound circuit object) and want it updated
        without having to re-bind the reference to a new object. Most
        callers should prefer `optimize`, which never mutates its
        input -- this method is a thin, explicit-opt-in convenience
        wrapper around it.

        Args:
            circuit: The circuit to optimize and overwrite in place.

        Returns:
            The same `OptimizationResult` `optimize` would have
            returned; `result.circuit` is a *new* object, distinct
            from (but now behaviourally/operations-equal to) the
            mutated ``circuit`` argument.

        Raises:
            InvalidOptimizationInputError: See `optimize`.
            OptimizationError: See `optimize`.
        """
        result = self.optimize(circuit)
        circuit.clear()
        for op in result.circuit.operations:
            circuit.add_gate(
                op.gate_name,
                list(op.targets),
                list(op.controls) if op.controls else None,
                op.theta,
            )
        logger.debug("optimize_in_place: circuit updated in place.")
        return result

    def verify_equivalence(
        self,
        original: Circuit,
        optimized: Circuit,
        *,
        tolerance: Optional[float] = None,
    ) -> bool:
        """Optionally checks that two circuits compute the same state.

        This is **not** run automatically by `optimize` -- simulating
        a circuit is comparatively expensive and every rewrite this
        module performs is already proven safe by construction (see
        the module and per-pass docstrings). This method exists as an
        opt-in sanity check for callers who want empirical
        confirmation as well (e.g. in `test_optimizer.py`), reusing
        the existing simulation infrastructure rather than
        implementing a second simulator here.

        Limitation -- global phase: two state vectors that differ only
        by an overall complex phase (``e^{i*phi}``) represent the same
        physical quantum state and are treated as equivalent here,
        since no measurement can ever distinguish them.

        Args:
            original: The circuit to compare against.
            optimized: The (typically optimizer-produced) circuit to
                check.
            tolerance: Absolute tolerance for the fidelity comparison.
                Defaults to this optimizer's configured `tolerance`.

        Returns:
            ``True`` if simulating both circuits from the ``|0...0>``
            state yields the same physical state (up to global phase)
            within tolerance.

        Raises:
            InvalidOptimizationInputError: If the two circuits have a
                different number of qubits.
        """
        if original.num_qubits != optimized.num_qubits:
            raise InvalidOptimizationInputError(
                "verify_equivalence requires both circuits to have the "
                f"same num_qubits; got {original.num_qubits} and "
                f"{optimized.num_qubits}."
            )

        tol = self.tolerance if tolerance is None else tolerance

        # Imported lazily: simulation is optional and this module must
        # not require gate_engine/statevector for ordinary optimize()
        # calls (see item 16/20 of the design spec).
        from simulator.gate_engine import GateEngine
        from simulator.statevector import StateVector

        state_original = StateVector(original.num_qubits)
        GateEngine().apply_operations(state_original, original.operations)

        state_optimized = StateVector(optimized.num_qubits)
        GateEngine().apply_operations(state_optimized, optimized.operations)

        return _states_equivalent_up_to_global_phase(
            state_original.amplitudes, state_optimized.amplitudes, tol
        )

    # ----------------------------------------------------------------
    # Optimization passes
    # ----------------------------------------------------------------
    def _remove_identity_gates(
        self, operations: list[CircuitOperation]
    ) -> _PassOutcome:
        """Removes operations that are provably the identity.

        Safety argument: an ``I`` gate is the identity matrix by
        definition. An `RX`/`RY`/`RZ` gate with ``theta`` within
        `tolerance` of exactly zero has a matrix within `tolerance` of
        the identity matrix (see `_is_zero_angle` for why *only* exact
        zero, not any multiple of ``2*pi``, is used). A `PHASE` gate
        with ``theta`` within `tolerance` of a multiple of ``2*pi`` is
        exactly the identity matrix (see `_is_zero_phase_angle`). In
        every case, removing the operation leaves the circuit's overall
        unitary completely unchanged (not merely unchanged up to global
        phase).

        Args:
            operations: Operations to scan, in circuit order.

        Returns:
            A `_PassOutcome` with the filtered operation list, whether
            anything was removed, and how many operations were removed.
        """
        result: list[CircuitOperation] = []
        removed = 0
        for op in operations:
            key = _canonical_gate_key(op.gate_name)
            theta = _coerce_theta(op.theta, context=f"Operation '{op.gate_name}'")

            if key == "I" and theta is None:
                removed += 1
                logger.debug(
                    "Removed identity gate '%s' on qubits %s.",
                    op.gate_name,
                    list(op.all_qubits),
                )
                continue
            if key in _ROTATION_GATE_KEYS and theta is not None:
                if _is_zero_angle(theta, self.tolerance):
                    removed += 1
                    logger.debug(
                        "Removed zero-angle %s(%.3g) on qubit %s.",
                        key,
                        theta,
                        op.targets,
                    )
                    continue
            if key == "PHASE" and theta is not None:
                if _is_zero_phase_angle(theta, self.tolerance):
                    removed += 1
                    logger.debug(
                        "Removed zero-equivalent PHASE(%.3g) on qubit %s.",
                        theta,
                        op.targets,
                    )
                    continue

            result.append(op)

        return _PassOutcome(operations=result, changed=removed > 0, count=removed)

    def _cancel_inverse_gates(
        self, operations: list[CircuitOperation]
    ) -> _PassOutcome:
        """Cancels pairs of gates that are exact inverses of each other.

        Two operations cancel only when, after tracking each qubit's
        most-recently-applied operation (see `_scan_and_merge`), they
        are found to be "effectively adjacent" (nothing else touched
        any of their shared qubits in between -- see that method's
        docstring for why this is safe even when other, disjoint-qubit
        gates physically sit between them in the stored list) *and*:

            * they act on exactly the same targets, in exactly the
              same target order, and exactly the same controls, in
              exactly the same control order (so `CNOT(0, 1)` never
              cancels against `CNOT(1, 0)`, matching design-spec
              example 25); and
            * either both are the same self-inverse fixed gate (see
              `SELF_INVERSE_GATE_KEYS`), or both are the same rotation
              axis (`RX`/`RY`/`RZ`) whose angles sum to (within
              `tolerance`) exactly zero -- see `_is_zero_angle` for why
              this uses an exact-zero check rather than a modulo-2*pi
              one.

        Args:
            operations: Operations to scan, in circuit order.

        Returns:
            A `_PassOutcome` with the reduced operation list, whether
            anything cancelled, and how many operations were removed.
        """
        return self._scan_and_merge(operations, self._try_cancel)

    def _combine_rotations(
        self, operations: list[CircuitOperation]
    ) -> _PassOutcome:
        """Merges adjacent same-axis rotations into a single rotation.

        Safety argument: `RX`, `RY`, and `RZ` are each one-parameter
        matrix exponentials of a fixed generator (``RX(a) = exp(-i * a
        * X / 2)``, and likewise for Y/Z). Exponentials of the *same*
        generator always commute and compose additively:
        ``RX(a) @ RX(b) == RX(a + b)`` exactly, for any real ``a`` and
        ``b`` -- this is a standard identity for one-parameter matrix
        Lie groups, not an approximation. Two `RX` gates applied to the
        same qubit back-to-back can therefore always be replaced by one
        `RX` gate with the summed angle (and likewise for `RY`/`RZ`),
        with zero loss of precision or behaviour. If the summed angle
        is (within `tolerance`) exactly zero, the merged gate is itself
        the identity and is dropped entirely -- see `_is_zero_angle`.

        This pass only fires on pairs that were *not* already caught by
        `_cancel_inverse_gates` (that pass runs first each iteration
        and already removes any pair summing to zero), so in practice
        it produces a single non-trivial merged rotation.

        Args:
            operations: Operations to scan, in circuit order.

        Returns:
            A `_PassOutcome` with the reduced operation list, whether
            anything combined, and how many merges occurred.
        """
        return self._scan_and_merge(operations, self._try_combine)

    def _reorder_independent_gates(
        self, operations: list[CircuitOperation]
    ) -> _PassOutcome:
        """Reorders the operation list into as-soon-as-possible (ASAP)
        schedule order, without changing behaviour.

        Safety argument: every operation is assigned a "layer" using
        exactly the same greedy scheduling rule `Circuit.circuit_depth`
        already uses -- an operation's layer is one past the latest
        layer any of its own qubits were last used in. By construction,
        if operation B shares *any* qubit with an earlier operation A,
        B's layer is strictly greater than A's layer (a shared-qubit
        gate can never be scheduled into or before the layer of the
        last gate that touched that qubit). The operations are then
        stably sorted by ``(layer, original_index)``.

        Because two operations can only ever end up in the same
        relative order change if they are in *different* layers, and
        operations in different layers by construction do not share
        any qubit, every actual position swap this sort performs is
        between operations acting on completely disjoint qubit sets --
        exactly the "two operations may be reordered only when they act
        on disjoint qubits" rule from the design spec. Operations that
        do share qubits (e.g. `X(q0)` then `H(q0)`) always land in
        strictly increasing layers and a stable sort by layer can never
        invert their relative order.

        This changes the circuit's *stored order* (and therefore what
        `Circuit.to_ascii`/`export_python` display) but never its
        unitary -- gates on disjoint qubits commute as tensor factors,
        so permuting their order leaves the overall operator unchanged.

        Args:
            operations: Operations to reorder, in circuit order.

        Returns:
            A `_PassOutcome` with the reordered operation list, whether
            the order actually changed, and how many operations ended
            up at a different index than before.
        """
        if not operations:
            return _PassOutcome(operations=[], changed=False, count=0)

        next_free_layer: dict[int, int] = {}
        layers: list[int] = []
        for op in operations:
            qubits = op.all_qubits
            start_layer = max(
                (next_free_layer.get(q, 0) for q in qubits), default=0
            )
            layers.append(start_layer)
            for q in qubits:
                next_free_layer[q] = start_layer + 1

        indexed = list(enumerate(operations))
        indexed.sort(key=lambda pair: (layers[pair[0]], pair[0]))
        new_operations = [op for _, op in indexed]

        moved = sum(
            1
            for original_index, (new_index, _) in enumerate(indexed)
            if original_index != new_index
        )

        if moved:
            logger.debug("Reordering pass moved %d operation(s).", moved)

        return _PassOutcome(
            operations=new_operations, changed=moved > 0, count=moved
        )

    # ----------------------------------------------------------------
    # Shared "scan and merge adjacent-per-qubit pairs" engine
    # ----------------------------------------------------------------
    def _scan_and_merge(
        self,
        operations: list[CircuitOperation],
        merge_fn: Callable[
            [CircuitOperation, CircuitOperation], Optional[CircuitOperation | object]
        ],
    ) -> _PassOutcome:
        """Single left-to-right pass that merges "effectively adjacent"
        operation pairs acting on an identical qubit set.

        For each qubit, this keeps a stack of indices into the
        in-progress result list, holding the operations (in order)
        that currently touch that qubit and have not yet been merged
        away. When a new operation ``curr`` arrives:

            * If every qubit ``curr`` touches currently has the *same*
              single operation ``prev`` on top of its stack, *and*
              ``prev`` touches exactly the same qubits (in the same
              target/control roles) as ``curr``, then nothing has
              happened to any of those qubits between ``prev`` and
              ``curr`` -- they are "effectively adjacent" even if other
              operations (necessarily on disjoint qubits) sit between
              them in the stored list. This is safe to treat as a true
              adjacency because operations on disjoint qubits commute
              (they act on different tensor factors of the state
              space), so nothing in between could have changed the
              outcome of merging ``prev`` and ``curr``.
            * ``merge_fn(prev, curr)`` is then consulted: `None` means
              no rule applies (both operations are kept, in order);
              the private `_CANCEL` sentinel means both operations
              vanish (their combined effect is the identity); any other
              return value is a `CircuitOperation` that replaces
              ``prev`` (``curr`` is dropped).
            * Otherwise ``curr`` is appended as a normal new operation.

        This is a single ``O(n)`` pass (amortized ``O(1)`` in stack
        push/pop per qubit-touch): finding a fixed point (e.g. fully
        collapsing ``X X X X`` to nothing) is achieved by the caller
        re-running passes to convergence in `optimize`, not by looping
        inside this method.

        Args:
            operations: Operations to scan, in circuit order.
            merge_fn: A 2-argument callable, either `_try_cancel` or
                `_try_combine`.

        Returns:
            A `_PassOutcome` with the merged operation list, whether
            anything changed, and how many operations were eliminated
            (two operations cancelling counts as ``2``; two operations
            combining into one counts as ``1``).
        """
        result: list[Optional[CircuitOperation]] = []
        qubit_stack: dict[int, list[int]] = {}
        merge_count = 0

        for op in operations:
            qubits = op.all_qubits
            candidate_index: Optional[int] = None
            consistent = bool(qubits)
            for qubit in qubits:
                stack = qubit_stack.get(qubit)
                top = stack[-1] if stack else None
                if candidate_index is None and top is not None:
                    candidate_index = top
                elif top != candidate_index:
                    consistent = False
                    break

            merged_outcome: Optional[CircuitOperation | object] = None
            if consistent and candidate_index is not None:
                predecessor = result[candidate_index]
                if predecessor is not None and predecessor.all_qubits == qubits:
                    merged_outcome = merge_fn(predecessor, op)

            if merged_outcome is _CANCEL:
                result[candidate_index] = None
                for qubit in qubits:
                    qubit_stack[qubit].pop()
                merge_count += 2
                logger.debug(
                    "Cancelled '%s' / '%s' pair on qubits %s.",
                    predecessor.gate_name,
                    op.gate_name,
                    list(qubits),
                )
            elif isinstance(merged_outcome, CircuitOperation):
                result[candidate_index] = merged_outcome
                merge_count += 1
                logger.debug(
                    "Combined '%s' / '%s' into '%s' on qubits %s.",
                    predecessor.gate_name,
                    op.gate_name,
                    merged_outcome.gate_name,
                    list(qubits),
                )
            else:
                result.append(op)
                new_index = len(result) - 1
                for qubit in qubits:
                    qubit_stack.setdefault(qubit, []).append(new_index)

        final_operations = [op for op in result if op is not None]
        return _PassOutcome(
            operations=final_operations,
            changed=merge_count > 0,
            count=merge_count,
        )

    def _try_cancel(
        self, prev: CircuitOperation, curr: CircuitOperation
    ) -> Optional[CircuitOperation | object]:
        """Merge rule for `_cancel_inverse_gates` (see `_scan_and_merge`).

        Args:
            prev: The earlier, "effectively adjacent" operation.
            curr: The later operation, on the identical qubit set.

        Returns:
            `_CANCEL` if the pair is a proven inverse pair; `None`
            otherwise.
        """
        if prev.targets != curr.targets or prev.controls != curr.controls:
            return None

        prev_key = _canonical_gate_key(prev.gate_name)
        curr_key = _canonical_gate_key(curr.gate_name)
        if prev_key != curr_key:
            return None

        if (
            prev_key in SELF_INVERSE_GATE_KEYS
            and prev.theta is None
            and curr.theta is None
        ):
            return _CANCEL

        if prev_key in _ROTATION_GATE_KEYS:
            prev_theta = _coerce_theta(prev.theta, context="cancellation check")
            curr_theta = _coerce_theta(curr.theta, context="cancellation check")
            if prev_theta is not None and curr_theta is not None:
                if _is_zero_angle(prev_theta + curr_theta, self.tolerance):
                    return _CANCEL

        return None

    def _try_combine(
        self, prev: CircuitOperation, curr: CircuitOperation
    ) -> Optional[CircuitOperation | object]:
        """Merge rule for `_combine_rotations` (see `_scan_and_merge`).

        Args:
            prev: The earlier, "effectively adjacent" operation.
            curr: The later operation, on the identical qubit set.

        Returns:
            `_CANCEL` if the combined angle is zero; a new merged
            `CircuitOperation` if the combined angle is non-zero;
            `None` if no combination rule applies.
        """
        if prev.targets != curr.targets or prev.controls != curr.controls:
            return None

        prev_key = _canonical_gate_key(prev.gate_name)
        curr_key = _canonical_gate_key(curr.gate_name)
        if prev_key != curr_key or prev_key not in _ROTATION_GATE_KEYS:
            return None

        prev_theta = _coerce_theta(prev.theta, context="combination check")
        curr_theta = _coerce_theta(curr.theta, context="combination check")
        if prev_theta is None or curr_theta is None:
            return None

        combined = prev_theta + curr_theta
        if _is_zero_angle(combined, self.tolerance):
            return _CANCEL

        return CircuitOperation(
            gate_name=prev.gate_name,
            targets=prev.targets,
            controls=prev.controls,
            theta=combined,
            step=prev.step,
        )

    # ----------------------------------------------------------------
    # Rebuilding / validation
    # ----------------------------------------------------------------
    @staticmethod
    def _rebuild_circuit(
        num_qubits: int, operations: list[CircuitOperation]
    ) -> Circuit:
        """Builds a brand-new `Circuit` from a final operation list.

        Uses `Circuit.add_gate` for every operation (rather than
        poking at private internals) so the rebuilt circuit goes
        through exactly the same validation every hand-built circuit
        does -- this module never bypasses `circuit.py`'s own
        invariants.

        Args:
            num_qubits: Size of the qubit register.
            operations: Final operations, in order.

        Returns:
            The newly constructed `Circuit`.
        """
        rebuilt = Circuit(num_qubits)
        for op in operations:
            rebuilt.add_gate(
                op.gate_name,
                list(op.targets),
                list(op.controls) if op.controls else None,
                op.theta,
            )
        return rebuilt

    @staticmethod
    def _validate_optimized_circuit(circuit: Circuit) -> None:
        """Validates an optimized circuit via `validator.validate_circuit`.

        Operations are passed as plain tuples (rather than the
        `CircuitOperation` objects directly) because `validate_circuit`
        expects an object exposing a ``.gate`` attribute, a mapping, or
        a tuple -- `CircuitOperation` exposes ``.gate_name``, not
        ``.gate``, so the tuple shape
        ``(gate_name, targets, controls, theta)`` is used, which
        `validate_circuit` natively supports without this module
        re-implementing any validation rule.

        Args:
            circuit: The freshly rebuilt optimized circuit.

        Raises:
            OptimizationError: If validation finds any error.
        """
        operation_tuples = [
            (op.gate_name, list(op.targets), list(op.controls), op.theta)
            for op in circuit.operations
        ]
        report = validate_circuit(
            operation_tuples, circuit.num_qubits, raise_on_error=False
        )
        if not report.is_valid:
            messages = "; ".join(str(issue) for issue in report.errors)
            raise OptimizationError(
                f"Optimized circuit failed validation: {messages}"
            )


# ==========================================================================
# Module-level helpers
# ==========================================================================
def _percentage(numerator: float, denominator: float) -> float:
    """Safely computes ``100 * numerator / denominator``.

    Args:
        numerator: Amount reduced.
        denominator: Original amount.

    Returns:
        The percentage, or ``0.0`` if ``denominator`` is ``0`` (an
        empty original circuit has nothing to reduce).
    """
    if denominator == 0:
        return 0.0
    return 100.0 * numerator / denominator


def _states_equivalent_up_to_global_phase(
    amplitudes_a: Any, amplitudes_b: Any, tolerance: float
) -> bool:
    """Checks whether two state vectors are equal up to a global phase.

    Two normalized state vectors ``|a>`` and ``|b>`` represent the same
    physical state exactly when their fidelity ``|<a|b>|`` is ``1``
    (any difference is an unobservable overall phase factor).

    Args:
        amplitudes_a: First state's amplitude array.
        amplitudes_b: Second state's amplitude array.
        tolerance: Absolute tolerance for ``1 - |<a|b>|``.

    Returns:
        ``True`` if the two states are equivalent up to global phase,
        within ``tolerance``.
    """
    import numpy as np

    a = np.asarray(amplitudes_a, dtype=complex)
    b = np.asarray(amplitudes_b, dtype=complex)
    if a.shape != b.shape:
        return False
    fidelity = abs(np.vdot(a, b))
    return bool(abs(1.0 - fidelity) < tolerance)
