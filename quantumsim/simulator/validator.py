"""validator.py

Centralized validation logic for QuantumSim.

This module is the single source of truth for *input validation* across
the simulator (``qubit.py``, ``statevector.py``, ``gates.py``,
``gate_engine.py``, and ``circuit.py``). It intentionally performs no
quantum-mechanical computation of its own -- no state evolution, no gate
application, no measurement. Every public function here either raises an
exception describing exactly what is wrong with its input, or -- for the
report-based APIs added alongside the original "fail loudly" API --
returns a :class:`ValidationReport` describing every problem found.

Two calling conventions:
    1. **Raising API** (unchanged from the original module). Functions
       such as :func:`validate_num_qubits` or :func:`validate_gate_qubits`
       raise ``TypeError``, ``ValueError``, or :class:`ValidationError`
       the instant something is wrong, exactly as before. Existing
       callers in ``qubit.py``, ``statevector.py``, ``gates.py``, and
       ``circuit.py`` do not need to change.
    2. **Report API** (new). :func:`validate_circuit` walks an entire
       circuit in a single pass and returns a :class:`ValidationReport`
       containing every error *and* warning found, plus summary
       statistics, instead of stopping at the first problem. Every
       exception raised by the module now carries a machine-readable
       ``.code`` attribute (a :class:`ValidationCode`) so the report API
       can classify failures without re-implementing the checks.

Design principles:
    * **Validate, never execute.** Nothing in this module mutates a
      ``Qubit``, a ``StateVector``, or a ``Circuit``. It only inspects
      arguments that *other* modules are about to use.
    * **Fail loudly, fail early -- by default.** The raising API is
      unchanged and remains the default for existing call sites.
    * **One rule, one implementation.** Every validation rule is
      implemented exactly once (as a raising function). The report API
      re-uses those same functions internally instead of duplicating
      their logic, so there is only ever one place to fix a bug in a
      given rule and the report API cannot silently drift from the
      raising API. See :func:`_collect`.
    * **No global mutable state, except an explicit extension point.**
      The only module-level object that is written to after import time
      is ``_GATE_ARITY``, and only through the public
      :func:`register_gate_arity` function -- an intentional hook so
      future modules (an optimizer, a QASM importer, an AI circuit
      analyzer) can teach the validator about new gates without editing
      this file.
    * **No side effects.** Every function is a pure function of its
      arguments, which makes each one independently unit-testable with
      pytest without any fixtures, mocks, or setup/teardown.

Typical usage (raising API, unchanged):

    from simulator.validator import (
        ValidationError,
        validate_num_qubits,
        validate_gate_qubits,
    )

    def build_register(num_qubits: int) -> None:
        validate_num_qubits(num_qubits)
        ...

    def apply_gate(gate, targets, controls=None) -> None:
        validate_gate_qubits(gate, targets, controls)
        ...

Typical usage (report API, new):

    from simulator.validator import validate_circuit

    report = validate_circuit(circuit.operations, circuit.num_qubits)
    if not report.is_valid:
        for error in report.errors:
            print(error)  # "VAL009 [op #3] gate=CNOT qubits=[1, 1]: ..."
    for warning in report.warnings:
        print(warning)
    print(report.statistics)

    # Or, to keep the old "raise immediately" behavior but with the
    # richer report built first:
    validate_circuit(circuit.operations, circuit.num_qubits, raise_on_error=True)
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, NoReturn, Sequence

import numpy as np

# ==========================================================================
# Constants
# ==========================================================================

#: Minimum number of qubits QuantumSim supports.
MIN_QUBITS: int = 1

#: Maximum number of qubits QuantumSim supports.
MAX_QUBITS: int = 4

#: Default absolute tolerance used for floating-point comparisons
#: (unitarity checks, normalization checks, etc.).
DEFAULT_TOLERANCE: float = 1e-8

#: Default upper bound on the number of operations a single circuit may
#: contain, used by :func:`validate_circuit_size` to guard against
#: pathologically large (and likely accidental) circuits.
DEFAULT_MAX_CIRCUIT_OPERATIONS: int = 10_000

#: Absolute tolerance (in radians, modulo 2*pi) used by
#: :func:`validate_circuit` to flag a rotation/phase gate as a
#: practically-no-op "negligible rotation" warning.
NEGLIGIBLE_ANGLE_TOLERANCE: float = 1e-6


# ==========================================================================
# Custom exception
# ==========================================================================
class ValidationError(Exception):
    """Raised when a validation rule that is not a plain type/value issue
    fails.

    ``TypeError`` and ``ValueError`` are used for the classic "wrong
    Python type" / "wrong value" cases (mirroring built-in conventions
    that the rest of the codebase already follows). ``ValidationError``
    is reserved for validations that are specific to QuantumSim's
    *domain* -- e.g. a gate being asked to act on the wrong number of
    qubits, or a control qubit colliding with a target qubit -- where
    neither built-in exception describes the failure precisely.

    Every exception raised by this module (including plain ``TypeError``
    and ``ValueError`` instances) is additionally tagged with a
    machine-readable ``.code`` attribute (a :class:`ValidationCode`) by
    the internal :func:`_fail` helper, so callers -- and this module's
    own report-based API -- can branch on *why* validation failed
    without parsing message strings.
    """

    code: "ValidationCode | None" = None


# ==========================================================================
# Validation codes and severities
# ==========================================================================
class Severity(str, Enum):
    """Severity of a single :class:`ValidationIssue`."""

    ERROR = "error"
    WARNING = "warning"


class ValidationCode(str, Enum):
    """Stable, machine-readable identifiers for every validation rule.

    Codes are intentionally never reused or renumbered once released, so
    that downstream tooling (the AI analyzer, CI lint rules, a QASM
    importer's error mapping) can key off them safely across QuantumSim
    versions. New rules should append a new code rather than repurpose
    an old one.
    """

    # -- Errors (VAL0xx) ---------------------------------------------------
    INVALID_NUM_QUBITS_TYPE = "VAL001"
    INVALID_NUM_QUBITS_RANGE = "VAL002"
    INVALID_QUBIT_INDEX_TYPE = "VAL003"
    INVALID_QUBIT_INDEX_RANGE = "VAL004"
    DUPLICATE_QUBIT_INDEX = "VAL005"
    EMPTY_TARGETS = "VAL006"
    DUPLICATE_TARGET = "VAL007"
    DUPLICATE_CONTROL = "VAL008"
    CONTROL_TARGET_OVERLAP = "VAL009"
    UNKNOWN_GATE = "VAL010"
    INVALID_GATE_ARITY = "VAL011"
    INVALID_THETA_TYPE = "VAL012"
    INVALID_THETA_VALUE = "VAL013"
    INVALID_MATRIX_TYPE = "VAL014"
    INVALID_MATRIX_SHAPE = "VAL015"
    MATRIX_NOT_UNITARY = "VAL016"
    CIRCUIT_TOO_LARGE = "VAL017"
    MALFORMED_OPERATION = "VAL018"

    # -- Warnings (WARN0xx) -------------------------------------------------
    EMPTY_CIRCUIT = "WARN001"
    UNUSED_QUBIT = "WARN002"
    IDENTITY_OPERATION = "WARN003"
    NEGLIGIBLE_ROTATION = "WARN004"
    DUPLICATE_CONSECUTIVE_GATE = "WARN005"


#: Human-readable, actionable recommendation shown alongside each code
#: unless a call site supplies a more specific one. Kept separate from
#: the (context-specific) ``message`` text so recommendations stay
#: consistent even as individual error messages evolve.
_RECOMMENDATIONS: dict[ValidationCode, str] = {
    ValidationCode.INVALID_NUM_QUBITS_TYPE: "Pass a plain Python int for num_qubits.",
    ValidationCode.INVALID_NUM_QUBITS_RANGE: (
        f"Choose a register size between {MIN_QUBITS} and {MAX_QUBITS}."
    ),
    ValidationCode.INVALID_QUBIT_INDEX_TYPE: "Pass a plain Python int for the qubit index.",
    ValidationCode.INVALID_QUBIT_INDEX_RANGE: (
        "Use an index within the register, or allocate a larger register."
    ),
    ValidationCode.DUPLICATE_QUBIT_INDEX: "Remove the repeated qubit index.",
    ValidationCode.EMPTY_TARGETS: "Supply at least one target qubit for this gate.",
    ValidationCode.DUPLICATE_TARGET: "Remove the repeated target qubit index.",
    ValidationCode.DUPLICATE_CONTROL: "Remove the repeated control qubit index.",
    ValidationCode.CONTROL_TARGET_OVERLAP: (
        "Use disjoint qubits for controls and targets; a qubit cannot "
        "control and be acted on by the same operation."
    ),
    ValidationCode.UNKNOWN_GATE: (
        "Check the gate name for typos, or register it with "
        "register_gate_arity() if it is a custom/composite gate."
    ),
    ValidationCode.INVALID_GATE_ARITY: (
        "Adjust the number of control/target qubits to match the gate's "
        "definition."
    ),
    ValidationCode.INVALID_THETA_TYPE: "Pass a plain Python int or float for theta.",
    ValidationCode.INVALID_THETA_VALUE: "Pass a finite rotation angle in radians.",
    ValidationCode.INVALID_MATRIX_TYPE: "Pass a numpy.ndarray for the gate matrix.",
    ValidationCode.INVALID_MATRIX_SHAPE: (
        "Ensure the matrix is square with shape (2**k, 2**k) for a "
        "k-qubit gate."
    ),
    ValidationCode.MATRIX_NOT_UNITARY: (
        "Double-check the matrix construction; U @ U-dagger must equal "
        "the identity within tolerance."
    ),
    ValidationCode.CIRCUIT_TOO_LARGE: (
        "Split the circuit, or pass a larger max_operations if this size "
        "is intentional."
    ),
    ValidationCode.MALFORMED_OPERATION: (
        "Ensure each operation exposes gate/targets (and optionally "
        "controls/theta) as attributes, mapping keys, or tuple elements."
    ),
    ValidationCode.EMPTY_CIRCUIT: "Add at least one gate before simulating.",
    ValidationCode.UNUSED_QUBIT: (
        "Remove the unused qubit(s) from the register, or add gates that "
        "act on them."
    ),
    ValidationCode.IDENTITY_OPERATION: (
        "Remove the identity gate; it has no effect on the state."
    ),
    ValidationCode.NEGLIGIBLE_ROTATION: (
        "Remove the rotation, or verify the angle -- it is a no-op "
        "modulo 2*pi."
    ),
    ValidationCode.DUPLICATE_CONSECUTIVE_GATE: (
        "Check whether the repeated gate is intentional; two identical "
        "self-inverse gates in a row (e.g. H, H or X, X) cancel out."
    ),
}

#: Gate symbols that are their own inverse; used only for the
#: (best-effort, non-authoritative) "redundant consecutive gate" warning
#: in :func:`validate_circuit`. This list intentionally does not affect
#: any error-raising validation -- it only feeds warnings.
_SELF_INVERSE_GATES: frozenset[str] = frozenset(
    {"I", "X", "Y", "Z", "H", "CNOT", "CX", "CZ", "SWAP", "CCX", "CSWAP"}
)


def _fail(exc_type: type[Exception], code: ValidationCode, message: str) -> NoReturn:
    """Raises ``exc_type(message)``, tagged with a machine-readable code.

    Centralizing every ``raise`` through this helper is what lets the
    report-based API (see :func:`_collect`) reuse the exact same
    validation logic as the raising API without duplicating any checks:
    it simply calls the raising function, catches the exception, and
    reads ``exc.code`` back off of it.

    Args:
        exc_type: Exception class to raise (``TypeError``, ``ValueError``,
            or :class:`ValidationError`).
        code: The :class:`ValidationCode` identifying which rule failed.
        message: Human-readable description of the failure.

    Raises:
        exc_type: Always. This function never returns.
    """
    exc = exc_type(message)
    exc.code = code  # type: ignore[attr-defined]
    raise exc


def _location_prefix(op_index: int | None) -> str:
    """Returns ``"Operation #<n>: "`` when ``op_index`` is given, else ``""``."""
    return f"Operation #{op_index}: " if op_index is not None else ""


# ==========================================================================
# Validation issue / report data model
# ==========================================================================
@dataclass(frozen=True)
class ValidationIssue:
    """A single validation finding (an error or a warning).

    Attributes:
        code: Stable machine-readable identifier, see
            :class:`ValidationCode`.
        severity: :attr:`Severity.ERROR` or :attr:`Severity.WARNING`.
        message: Human-readable description of what is wrong.
        operation_index: Index of the offending operation within the
            circuit's operation list, or ``None`` if the issue is not
            tied to a specific operation (e.g. an invalid ``num_qubits``).
        gate: Name/symbol of the offending gate, if applicable.
        qubits: The qubit indices involved (controls + targets, in that
            order), if applicable.
        recommendation: A short, actionable suggestion for how to fix
            (errors) or address (warnings) the issue.
    """

    code: ValidationCode
    severity: Severity
    message: str
    operation_index: int | None = None
    gate: str | None = None
    qubits: tuple[int, ...] | None = None
    recommendation: str | None = None

    def __str__(self) -> str:
        parts = [self.code.value]
        if self.operation_index is not None:
            parts.append(f"[op #{self.operation_index}]")
        if self.gate is not None:
            parts.append(f"gate={self.gate}")
        if self.qubits is not None:
            parts.append(f"qubits={list(self.qubits)}")
        header = " ".join(parts)
        text = f"{header}: {self.message}"
        if self.recommendation:
            text += f" -> {self.recommendation}"
        return text


@dataclass
class ValidationReport:
    """Aggregated result of validating a circuit (or a batch of checks).

    Unlike the raising API, building a :class:`ValidationReport` never
    raises on the first problem found -- it keeps checking so a caller
    (a linter, an IDE integration, the AI circuit analyzer) can show the
    user everything wrong with a circuit at once.

    Attributes:
        errors: Issues that make the circuit invalid to execute.
        warnings: Non-fatal issues (redundant gates, unused qubits, ...)
            that do not prevent execution.
        statistics: Summary counters gathered while building the report,
            e.g. ``{"num_operations": 12, "gate_counts": {...}, ...}``.
            Exact keys are documented on :func:`validate_circuit`.
    """

    errors: list[ValidationIssue] = field(default_factory=list)
    warnings: list[ValidationIssue] = field(default_factory=list)
    statistics: dict[str, Any] = field(default_factory=dict)

    @property
    def is_valid(self) -> bool:
        """bool: ``True`` if no errors were recorded (warnings are OK)."""
        return not self.errors

    @property
    def has_warnings(self) -> bool:
        """bool: ``True`` if at least one warning was recorded."""
        return bool(self.warnings)

    def __bool__(self) -> bool:
        return self.is_valid

    def raise_if_invalid(self) -> None:
        """Raises :class:`ValidationError` if the report contains errors.

        This is what backs ``validate_circuit(..., raise_on_error=True)``
        and lets callers opt back into "fail loudly" semantics after
        collecting a full report.

        Raises:
            ValidationError: If ``self.errors`` is non-empty. The
                exception's ``.code`` is the code of the first error, and
                its message summarizes up to five errors plus a count of
                any remainder.
        """
        if not self.errors:
            return
        preview = "; ".join(str(issue) for issue in self.errors[:5])
        remainder = len(self.errors) - 5
        if remainder > 0:
            preview += f"; (+{remainder} more error(s))"
        _fail(
            ValidationError,
            self.errors[0].code,
            f"Circuit validation failed with {len(self.errors)} error(s): {preview}",
        )

    def summary(self) -> str:
        """Returns a short one-line human-readable summary of the report."""
        return (
            f"{len(self.errors)} error(s), {len(self.warnings)} warning(s) "
            f"across {self.statistics.get('num_operations', '?')} operation(s)"
        )


def _collect(
    issues: list[ValidationIssue],
    func: Callable[..., None],
    *args: Any,
    op_index: int | None = None,
    gate: str | None = None,
    qubits: tuple[int, ...] | None = None,
    **kwargs: Any,
) -> bool:
    """Runs a raising validator and records a failure as a `ValidationIssue`.

    This is the sole bridge between the raising API and the report API:
    every check in :func:`validate_circuit` is expressed as "call the
    existing raising function, and if it raises, remember why" instead
    of re-implementing the rule. This guarantees the two APIs can never
    disagree about what counts as invalid, and means each rule is still
    only implemented once (see the module docstring's "One rule, one
    implementation" principle).

    Args:
        issues: List to append a :class:`ValidationIssue` to on failure.
        func: A raising validator function, e.g. :func:`validate_theta`.
        *args: Positional arguments forwarded to ``func``.
        op_index: Operation index to attach to the issue, if any.
        gate: Gate name to attach to the issue, if any.
        qubits: Qubit indices to attach to the issue, if any.
        **kwargs: Keyword arguments forwarded to ``func``.

    Returns:
        ``True`` if ``func`` succeeded (no issue appended), ``False`` if
        it raised and an issue was recorded.
    """
    try:
        func(*args, **kwargs)
    except (TypeError, ValueError, ValidationError) as exc:
        code = getattr(exc, "code", None) or ValidationCode.MALFORMED_OPERATION
        issues.append(
            ValidationIssue(
                code=code,
                severity=Severity.ERROR,
                message=str(exc),
                operation_index=op_index,
                gate=gate,
                qubits=qubits,
                recommendation=_RECOMMENDATIONS.get(code),
            )
        )
        return False
    return True


def _warn(
    warnings_out: list[ValidationIssue],
    code: ValidationCode,
    message: str,
    *,
    op_index: int | None = None,
    gate: str | None = None,
    qubits: tuple[int, ...] | None = None,
    recommendation: str | None = None,
) -> None:
    """Appends a warning-severity :class:`ValidationIssue` to ``warnings_out``."""
    warnings_out.append(
        ValidationIssue(
            code=code,
            severity=Severity.WARNING,
            message=message,
            operation_index=op_index,
            gate=gate,
            qubits=qubits,
            recommendation=recommendation or _RECOMMENDATIONS.get(code),
        )
    )


# ==========================================================================
# Internal lookup tables
# ==========================================================================
# Canonical gate identifier -> (number_of_controls, number_of_targets).
#
# Keys are normalized gate symbols/names (see `_normalize_gate_key`) for
# every gate defined in `gates.py`, including its documented aliases, so
# that `validate_gate_qubits` can be called with either a `Gate` instance
# (its `.symbol` is matched first, then `.name`) or a bare string such as
# "H", "cnot", "Toffoli", or "CSWAP".
#
# Mutable by design: `register_gate_arity` is the supported way for other
# modules (an optimizer that synthesizes composite gates, a QASM
# importer, an AI analyzer) to extend this table without editing this
# file. See the "Extensibility" section near the bottom of this module.
_GATE_ARITY: dict[str, tuple[int, int]] = {
    # -- Fixed single-qubit gates: 0 controls, 1 target -------------------
    "I": (0, 1), "ID": (0, 1), "IDENTITY": (0, 1),
    "X": (0, 1), "PAULIX": (0, 1), "NOT": (0, 1),
    "Y": (0, 1), "PAULIY": (0, 1),
    "Z": (0, 1), "PAULIZ": (0, 1),
    "H": (0, 1), "HADAMARD": (0, 1),
    "S": (0, 1),
    "SDG": (0, 1), "SDAG": (0, 1), "SDAGGER": (0, 1),
    "T": (0, 1),
    "TDG": (0, 1), "TDAG": (0, 1), "TDAGGER": (0, 1),
    "MEASURE": (0, 1), "M": (0, 1), "MEASUREMENT": (0, 1),
    # -- Parameterized single-qubit gates: 0 controls, 1 target -----------
    "RX": (0, 1), "RY": (0, 1), "RZ": (0, 1),
    "PHASE": (0, 1), "P": (0, 1), "U1": (0, 1),
    # -- Two-qubit gates ----------------------------------------------------
    "CNOT": (1, 1), "CX": (1, 1),
    "CZ": (1, 1),
    "SWAP": (0, 2),
    # -- Three-qubit gates ----------------------------------------------------
    "CCX": (2, 1), "TOFFOLI": (2, 1), "CCNOT": (2, 1),
    "CSWAP": (1, 2), "FREDKIN": (1, 2),
}

# Gate keys treated as parameterized (require a theta) purely for the
# "identity operation" / "negligible rotation" warnings in
# `validate_circuit`. Kept separate from `_GATE_ARITY` since arity and
# "does it take an angle" are orthogonal properties.
_PARAMETERIZED_GATE_KEYS: frozenset[str] = frozenset({"RX", "RY", "RZ", "PHASE", "P", "U1"})

# Characters kept when normalizing a gate identifier; everything else
# (spaces, parentheses, underscores, hyphens, ...) is stripped.
_NON_ALNUM_RE = re.compile(r"[^A-Z0-9]+")


def _normalize_gate_key(value: str) -> str:
    """Normalizes a raw gate name/symbol into a lookup key.

    Uppercases the string, maps the Unicode dagger character (``†``),
    commonly used for ``S†``/``T†`` symbols, to the ASCII sequence
    ``"DG"``, and strips every remaining non-alphanumeric character.

    Args:
        value: Raw gate symbol or name, e.g. ``"cnot"``, ``"S†"``,
            ``"T-dagger"``, ``"S (Phase)"``.

    Returns:
        A normalized, uppercase, alphanumeric-only key suitable for
        looking up in :data:`_GATE_ARITY`.
    """
    upper = value.strip().upper().replace("\u2020", "DG")
    return _NON_ALNUM_RE.sub("", upper)


def _resolve_gate_key(gate: Any) -> str:
    """Resolves a gate reference (string or gate-like object) to a key.

    Args:
        gate: Either a plain string gate name/symbol/alias (e.g.
            ``"H"``, ``"cnot"``, ``"Toffoli"``), or an object exposing a
            ``symbol`` and/or ``name`` attribute (such as ``gates.Gate``).
            When an object exposes both, ``symbol`` is preferred because
            it matches the compact identifiers (``"CX"``, ``"CCX"``,
            ``"S\u2020"``) used throughout the rest of the simulator.

    Returns:
        A normalized lookup key (see :func:`_normalize_gate_key`).

    Raises:
        TypeError: If ``gate`` is neither a string nor an object with a
            ``symbol``/``name`` attribute.
    """
    if isinstance(gate, str):
        return _normalize_gate_key(gate)

    for attribute in ("symbol", "name"):
        candidate = getattr(gate, attribute, None)
        if isinstance(candidate, str) and candidate:
            return _normalize_gate_key(candidate)

    _fail(
        TypeError,
        ValidationCode.UNKNOWN_GATE,
        "gate must be a string (gate name/symbol/alias) or an object "
        f"exposing a 'symbol' or 'name' attribute, got {type(gate).__name__}",
    )


def _gate_label(gate: Any) -> str:
    """Best-effort human-readable label for a gate, for issue messages.

    Unlike :func:`_resolve_gate_key`, this never raises -- it falls back
    to ``str(gate)`` so it stays safe to call from warning/report code
    paths even for malformed gate references.
    """
    if isinstance(gate, str):
        return gate
    for attribute in ("symbol", "name"):
        candidate = getattr(gate, attribute, None)
        if isinstance(candidate, str) and candidate:
            return candidate
    return str(gate)


def register_gate_arity(name: str, num_controls: int, num_targets: int) -> None:
    """Registers (or overrides) the control/target arity for a gate.

    This is the supported extension point for teaching the validator
    about gates it doesn't already know -- without modifying this
    module. Intended consumers include (but are not limited to):

        * A future ``optimizer.py`` pass that synthesizes new composite
          or decomposed gates and wants them to remain validate-able.
        * A QASM importer that maps OpenQASM gate names onto
          QuantumSim's identifiers.
        * An AI circuit analyzer/generator that introduces experimental
          gate types ahead of them landing in ``gates.py``.

    Args:
        name: Gate name/symbol/alias, in any spelling normally accepted
            (case-insensitive, punctuation-insensitive; see
            :func:`_normalize_gate_key`).
        num_controls: Number of control qubits the gate expects.
        num_targets: Number of target qubits the gate expects.

    Returns:
        None.

    Raises:
        TypeError: If ``name`` is not a non-empty ``str``, or if either
            count is not an ``int``.
        ValueError: If either count is negative, or both are zero (a
            gate must act on at least one qubit).
    """
    if not isinstance(name, str) or not name.strip():
        raise TypeError(f"name must be a non-empty str, got {type(name).__name__}")
    if isinstance(num_controls, bool) or not isinstance(num_controls, int):
        raise TypeError(
            f"num_controls must be an int, got {type(num_controls).__name__}"
        )
    if isinstance(num_targets, bool) or not isinstance(num_targets, int):
        raise TypeError(
            f"num_targets must be an int, got {type(num_targets).__name__}"
        )
    if num_controls < 0 or num_targets < 0:
        raise ValueError("num_controls and num_targets must both be non-negative")
    if num_controls == 0 and num_targets == 0:
        raise ValueError("A gate must act on at least one control or target qubit")

    _GATE_ARITY[_normalize_gate_key(name)] = (num_controls, num_targets)


# ==========================================================================
# Qubit-count / index validation
# ==========================================================================
def validate_num_qubits(num_qubits: int) -> None:
    """Validates a qubit-register size against the simulator's bounds.

    Args:
        num_qubits: Proposed number of qubits for a register.

    Returns:
        None.

    Raises:
        TypeError: If ``num_qubits`` is not an ``int`` (``bool`` is
            rejected too, since ``bool`` is a subclass of ``int`` in
            Python but is never a semantically valid qubit count).
        ValueError: If ``num_qubits`` is outside the inclusive range
            ``[MIN_QUBITS, MAX_QUBITS]``.
    """
    if isinstance(num_qubits, bool) or not isinstance(num_qubits, int):
        _fail(
            TypeError,
            ValidationCode.INVALID_NUM_QUBITS_TYPE,
            f"num_qubits must be an int, got {type(num_qubits).__name__}",
        )
    if num_qubits < MIN_QUBITS or num_qubits > MAX_QUBITS:
        _fail(
            ValueError,
            ValidationCode.INVALID_NUM_QUBITS_RANGE,
            f"num_qubits must be between {MIN_QUBITS} and {MAX_QUBITS} "
            f"(inclusive), got {num_qubits}",
        )


def validate_qubit_index(
    index: int, total_qubits: int, *, op_index: int | None = None
) -> None:
    """Validates a single qubit index against a register size.

    Args:
        index: Proposed qubit index.
        total_qubits: Number of qubits in the register ``index`` is
            being checked against.
        op_index: Optional operation index, used only to enrich the
            error message when this check runs as part of validating a
            larger circuit (see :func:`validate_circuit`).

    Returns:
        None.

    Raises:
        TypeError: If ``index`` or ``total_qubits`` is not an ``int``.
        ValueError: If ``total_qubits`` is not positive, or if ``index``
            is negative or is not strictly less than ``total_qubits``.
    """
    prefix = _location_prefix(op_index)

    if isinstance(total_qubits, bool) or not isinstance(total_qubits, int):
        _fail(
            TypeError,
            ValidationCode.INVALID_QUBIT_INDEX_TYPE,
            f"{prefix}total_qubits must be an int, got "
            f"{type(total_qubits).__name__}",
        )
    if total_qubits < 1:
        _fail(
            ValueError,
            ValidationCode.INVALID_QUBIT_INDEX_RANGE,
            f"{prefix}total_qubits must be a positive integer, got {total_qubits}",
        )

    if isinstance(index, bool) or not isinstance(index, int):
        _fail(
            TypeError,
            ValidationCode.INVALID_QUBIT_INDEX_TYPE,
            f"{prefix}qubit index must be an int, got {type(index).__name__}",
        )
    if index < 0 or index >= total_qubits:
        _fail(
            ValueError,
            ValidationCode.INVALID_QUBIT_INDEX_RANGE,
            f"{prefix}qubit index {index} is out of range for a "
            f"{total_qubits}-qubit register (valid range: 0 to "
            f"{total_qubits - 1})",
        )


def validate_qubit_indices(
    indices: Sequence[int], total_qubits: int, *, op_index: int | None = None
) -> None:
    """Validates a non-empty collection of qubit indices.

    Args:
        indices: Sequence of qubit indices to validate.
        total_qubits: Number of qubits in the register the indices are
            being checked against.
        op_index: Optional operation index, for error-message context.

    Returns:
        None.

    Raises:
        TypeError: If ``indices`` is not a sequence, or if any element
            (or ``total_qubits``) is not an ``int``.
        ValueError: If ``indices`` is empty, if any index is out of
            range, or if ``indices`` contains a duplicate value.
    """
    prefix = _location_prefix(op_index)

    if isinstance(indices, (str, bytes)) or not isinstance(indices, Sequence):
        _fail(
            TypeError,
            ValidationCode.INVALID_QUBIT_INDEX_TYPE,
            f"{prefix}indices must be a sequence of int, got "
            f"{type(indices).__name__}",
        )
    if len(indices) == 0:
        _fail(
            ValueError,
            ValidationCode.EMPTY_TARGETS,
            f"{prefix}indices must contain at least one qubit index",
        )

    seen: set[int] = set()
    for index in indices:
        validate_qubit_index(index, total_qubits, op_index=op_index)
        if index in seen:
            _fail(
                ValueError,
                ValidationCode.DUPLICATE_QUBIT_INDEX,
                f"{prefix}duplicate qubit index {index} in indices",
            )
        seen.add(index)


# ==========================================================================
# Control / target validation
# ==========================================================================
def validate_controls_targets(
    controls: Sequence[int],
    targets: Sequence[int],
    total_qubits: int,
    *,
    op_index: int | None = None,
    gate: Any = None,
) -> None:
    """Validates a set of control and target qubit indices together.

    Unlike :func:`validate_qubit_indices`, ``controls`` may legitimately
    be empty (most gates, e.g. ``H`` or ``SWAP``, have no controls at
    all), so emptiness is only enforced for ``targets``.

    Args:
        controls: Control qubit indices (may be empty).
        targets: Target qubit indices (must be non-empty).
        total_qubits: Number of qubits in the register.
        op_index: Optional operation index, for error-message context.
        gate: Optional gate name/object, included in error messages for
            context (e.g. ``"CNOT"``) when validating as part of a
            circuit.

    Returns:
        None.

    Raises:
        TypeError: If ``controls``/``targets`` are not sequences of
            ``int``, propagated from :func:`validate_qubit_index`.
        ValueError: If ``targets`` is empty, or if ``controls`` or
            ``targets`` individually contain duplicates or out-of-range
            indices.
        ValidationError: If a qubit index appears in both ``controls``
            and ``targets``.
    """
    prefix = _location_prefix(op_index)
    gate_label = f"gate '{_gate_label(gate)}': " if gate is not None else ""

    if isinstance(controls, (str, bytes)) or not isinstance(controls, Sequence):
        _fail(
            TypeError,
            ValidationCode.INVALID_QUBIT_INDEX_TYPE,
            f"{prefix}{gate_label}controls must be a sequence of int, got "
            f"{type(controls).__name__}",
        )
    if isinstance(targets, (str, bytes)) or not isinstance(targets, Sequence):
        _fail(
            TypeError,
            ValidationCode.INVALID_QUBIT_INDEX_TYPE,
            f"{prefix}{gate_label}targets must be a sequence of int, got "
            f"{type(targets).__name__}",
        )
    if len(targets) == 0:
        _fail(
            ValueError,
            ValidationCode.EMPTY_TARGETS,
            f"{prefix}{gate_label}targets must contain at least one qubit index",
        )

    seen_controls: set[int] = set()
    for index in controls:
        validate_qubit_index(index, total_qubits, op_index=op_index)
        if index in seen_controls:
            _fail(
                ValueError,
                ValidationCode.DUPLICATE_CONTROL,
                f"{prefix}{gate_label}duplicate control qubit index {index}",
            )
        seen_controls.add(index)

    seen_targets: set[int] = set()
    for index in targets:
        validate_qubit_index(index, total_qubits, op_index=op_index)
        if index in seen_targets:
            _fail(
                ValueError,
                ValidationCode.DUPLICATE_TARGET,
                f"{prefix}{gate_label}duplicate target qubit index {index}",
            )
        seen_targets.add(index)

    overlap = seen_controls & seen_targets
    if overlap:
        _fail(
            ValidationError,
            ValidationCode.CONTROL_TARGET_OVERLAP,
            f"{prefix}{gate_label}control and target qubits must not "
            f"overlap, but qubit(s) {sorted(overlap)} appear in both",
        )


# ==========================================================================
# Gate arity validation
# ==========================================================================
def validate_gate_qubits(
    gate: Any,
    targets: Sequence[int],
    controls: Sequence[int] | None = None,
    *,
    op_index: int | None = None,
) -> None:
    """Validates that a gate is being applied to the right number of
    control and target qubits.

    Examples of the arity rules enforced:
        * Single-qubit gates (``H``, ``X``, ``RX``, ...): exactly one
          target, zero controls.
        * Two-qubit controlled gates (``CNOT``, ``CZ``): one control,
          one target.
        * ``SWAP``: zero controls, two targets.
        * ``CCX`` (Toffoli): two controls, one target.
        * ``CSWAP`` (Fredkin): one control, two targets.
        * Any gate registered via :func:`register_gate_arity`.

    Args:
        gate: Either a string gate name/symbol/alias, or a gate-like
            object exposing a ``symbol`` and/or ``name`` attribute (such
            as ``gates.Gate``).
        targets: Proposed target qubit indices for this application.
        controls: Proposed control qubit indices for this application.
            Defaults to no controls when omitted.
        op_index: Optional operation index, for error-message context.

    Returns:
        None.

    Raises:
        TypeError: If ``gate`` cannot be identified (see
            :func:`_resolve_gate_key`), or if ``targets``/``controls``
            are not sequences.
        ValidationError: If the gate is not recognized, or if the
            number of controls or targets supplied does not match what
            the gate requires.
    """
    prefix = _location_prefix(op_index)
    controls = list(controls) if controls is not None else []
    targets = list(targets)
    label = _gate_label(gate)

    key = _resolve_gate_key(gate)

    if key not in _GATE_ARITY:
        _fail(
            ValidationError,
            ValidationCode.UNKNOWN_GATE,
            f"{prefix}unknown gate '{label}'; cannot determine its qubit "
            "arity",
        )

    expected_controls, expected_targets = _GATE_ARITY[key]

    if len(controls) != expected_controls:
        _fail(
            ValidationError,
            ValidationCode.INVALID_GATE_ARITY,
            f"{prefix}gate '{label}' requires exactly {expected_controls} "
            f"control qubit(s), got {len(controls)} ({controls})",
        )
    if len(targets) != expected_targets:
        _fail(
            ValidationError,
            ValidationCode.INVALID_GATE_ARITY,
            f"{prefix}gate '{label}' requires exactly {expected_targets} "
            f"target qubit(s), got {len(targets)} ({targets})",
        )


# ==========================================================================
# Rotation angle validation
# ==========================================================================
def validate_theta(theta: Any, *, op_index: int | None = None, gate: Any = None) -> None:
    """Validates a rotation/phase angle used by parameterized gates.

    Args:
        theta: Proposed angle, in radians.
        op_index: Optional operation index, for error-message context.
        gate: Optional gate name/object, for error-message context.

    Returns:
        None.

    Raises:
        TypeError: If ``theta`` is not a plain ``int`` or ``float``
            (``bool``, ``None``, strings, lists, complex numbers, and
            NumPy scalar types are all rejected).
        ValueError: If ``theta`` is ``NaN`` or infinite.
    """
    prefix = _location_prefix(op_index)
    gate_label = f"gate '{_gate_label(gate)}': " if gate is not None else ""

    if isinstance(theta, bool) or not isinstance(theta, (int, float)):
        _fail(
            TypeError,
            ValidationCode.INVALID_THETA_TYPE,
            f"{prefix}{gate_label}theta must be an int or float, got "
            f"{type(theta).__name__}",
        )
    if math.isnan(theta):
        _fail(
            ValueError,
            ValidationCode.INVALID_THETA_VALUE,
            f"{prefix}{gate_label}theta must not be NaN",
        )
    if math.isinf(theta):
        _fail(
            ValueError,
            ValidationCode.INVALID_THETA_VALUE,
            f"{prefix}{gate_label}theta must be finite, got an infinite value",
        )


def _is_negligible_angle(theta: Any, tol: float = NEGLIGIBLE_ANGLE_TOLERANCE) -> bool:
    """Returns True if ``theta`` is a practical no-op rotation.

    A rotation/phase angle is considered negligible when it is within
    ``tol`` of a multiple of ``2*pi`` (including zero), since such a
    gate leaves the state unchanged up to global phase considerations
    already handled by the underlying rotation matrices.

    This is a *warning* heuristic only -- it never raises and never
    affects whether a circuit is considered valid.
    """
    if isinstance(theta, bool) or not isinstance(theta, (int, float)):
        return False
    if math.isnan(theta) or math.isinf(theta):
        return False
    remainder = math.fmod(theta, 2 * math.pi)
    if remainder < 0:
        remainder += 2 * math.pi
    return math.isclose(remainder, 0.0, abs_tol=tol) or math.isclose(
        remainder, 2 * math.pi, abs_tol=tol
    )


# ==========================================================================
# Matrix validation
# ==========================================================================
def validate_matrix(matrix: Any, num_qubits: int, *, op_index: int | None = None) -> None:
    """Validates that a matrix is a well-formed unitary gate matrix.

    Args:
        matrix: Proposed gate matrix.
        num_qubits: Number of qubits the matrix should act on; the
            matrix must have shape ``(2 ** num_qubits, 2 ** num_qubits)``.
        op_index: Optional operation index, for error-message context.

    Returns:
        None.

    Raises:
        TypeError: If ``matrix`` is not a ``numpy.ndarray``, or if
            ``num_qubits`` is not an ``int``. Note that this function
            accepts any positive ``num_qubits``, not just values within
            ``[MIN_QUBITS, MAX_QUBITS]``, since a gate matrix may act on
            a subset of a larger register.
        ValueError: If ``num_qubits`` is not positive.
        ValidationError: If the matrix is not 2D/square, does not have
            the expected dimension for ``num_qubits``, or is not
            unitary.
    """
    prefix = _location_prefix(op_index)

    if not isinstance(matrix, np.ndarray):
        _fail(
            TypeError,
            ValidationCode.INVALID_MATRIX_TYPE,
            f"{prefix}matrix must be a numpy.ndarray, got {type(matrix).__name__}",
        )

    if isinstance(num_qubits, bool) or not isinstance(num_qubits, int):
        _fail(
            TypeError,
            ValidationCode.INVALID_NUM_QUBITS_TYPE,
            f"{prefix}num_qubits must be an int, got {type(num_qubits).__name__}",
        )
    if num_qubits < 1:
        _fail(
            ValueError,
            ValidationCode.INVALID_NUM_QUBITS_RANGE,
            f"{prefix}num_qubits must be a positive integer, got {num_qubits}",
        )

    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        _fail(
            ValidationError,
            ValidationCode.INVALID_MATRIX_SHAPE,
            f"{prefix}matrix must be square, got shape {matrix.shape}",
        )

    dimension = expected_dimension(num_qubits)
    if matrix.shape[0] != dimension:
        _fail(
            ValidationError,
            ValidationCode.INVALID_MATRIX_SHAPE,
            f"{prefix}matrix has dimension {matrix.shape[0]}, expected "
            f"{dimension} for {num_qubits} qubit(s)",
        )

    if not is_unitary(matrix):
        _fail(
            ValidationError,
            ValidationCode.MATRIX_NOT_UNITARY,
            f"{prefix}matrix is not unitary (U @ U-dagger != I within "
            f"tolerance {DEFAULT_TOLERANCE})",
        )


# ==========================================================================
# Circuit-size validation
# ==========================================================================
def validate_circuit_size(
    num_operations: int,
    max_operations: int = DEFAULT_MAX_CIRCUIT_OPERATIONS,
) -> None:
    """Validates that a circuit's operation count is within bounds.

    Args:
        num_operations: Proposed number of operations (gate
            applications) in a circuit.
        max_operations: Maximum number of operations permitted. Defaults
            to :data:`DEFAULT_MAX_CIRCUIT_OPERATIONS` (10,000).

    Returns:
        None.

    Raises:
        TypeError: If ``num_operations`` or ``max_operations`` is not
            an ``int``.
        ValueError: If ``num_operations`` is negative, or if
            ``num_operations`` exceeds ``max_operations``.
    """
    if isinstance(num_operations, bool) or not isinstance(num_operations, int):
        _fail(
            TypeError,
            ValidationCode.CIRCUIT_TOO_LARGE,
            f"num_operations must be an int, got {type(num_operations).__name__}",
        )
    if isinstance(max_operations, bool) or not isinstance(max_operations, int):
        _fail(
            TypeError,
            ValidationCode.CIRCUIT_TOO_LARGE,
            f"max_operations must be an int, got {type(max_operations).__name__}",
        )
    if num_operations < 0:
        _fail(
            ValueError,
            ValidationCode.CIRCUIT_TOO_LARGE,
            f"num_operations must be non-negative, got {num_operations}",
        )
    if num_operations > max_operations:
        _fail(
            ValueError,
            ValidationCode.CIRCUIT_TOO_LARGE,
            f"circuit has {num_operations} operations, which exceeds the "
            f"maximum of {max_operations}",
        )


# ==========================================================================
# Whole-circuit validation (report API)
# ==========================================================================
def _extract_operation(
    op: Any, index: int
) -> tuple[Any, list[int], list[int], float | None]:
    """Extracts ``(gate, targets, controls, theta)`` from a circuit operation.

    This module is deliberately decoupled from ``circuit.py``'s exact
    ``Operation``/``Instruction`` representation, so it accepts any of
    three common shapes:

        * An object exposing ``.gate`` and ``.targets`` attributes, and
          optionally ``.controls`` and ``.theta`` (or ``.params``).
        * A mapping with keys ``"gate"`` and ``"targets"``, and
          optionally ``"controls"`` / ``"theta"``.
        * A ``(gate, targets)``, ``(gate, targets, controls)``, or
          ``(gate, targets, controls, theta)`` tuple/list.

    Args:
        op: A single circuit operation in any of the shapes above.
        index: The operation's position in the circuit, used only to
            build a helpful error message.

    Returns:
        A ``(gate, targets, controls, theta)`` tuple. ``controls`` is
        always a (possibly empty) list; ``theta`` is ``None`` when the
        operation has no angle parameter.

    Raises:
        ValidationError: If ``op`` does not match any supported shape.
    """
    if isinstance(op, Mapping):
        gate_val = op.get("gate") or op.get("gate_name") or op.get("type")
        if not gate_val or "targets" not in op:
            _fail(
                ValidationError,
                ValidationCode.MALFORMED_OPERATION,
                f"Operation #{index} is a mapping but is missing the "
                "required 'gate'/'gate_name' and/or 'targets' key(s)",
            )
        theta = op.get("theta", op.get("params"))
        if isinstance(theta, dict):
            theta = theta.get("theta")
        return (
            gate_val,
            list(op["targets"]),
            list(op.get("controls") or []),
            theta,
        )

    if (hasattr(op, "gate") or hasattr(op, "gate_name")) and hasattr(op, "targets"):
        gate_val = getattr(op, "gate", None) or getattr(op, "gate_name", None)
        theta = getattr(op, "theta", None)
        if theta is None:
            theta = getattr(op, "params", None)
        controls = getattr(op, "controls", None) or []
        return gate_val, list(op.targets), list(controls), theta

    if isinstance(op, (tuple, list)):
        if len(op) < 2:
            _fail(
                ValidationError,
                ValidationCode.MALFORMED_OPERATION,
                f"Operation #{index} is a {len(op)}-element tuple/list; "
                "expected at least (gate, targets)",
            )
        gate, targets = op[0], list(op[1])
        controls = list(op[2]) if len(op) > 2 and op[2] else []
        theta = op[3] if len(op) > 3 else None
        return gate, targets, controls, theta

    _fail(
        ValidationError,
        ValidationCode.MALFORMED_OPERATION,
        f"Operation #{index} of type {type(op).__name__} is not a "
        "recognized circuit-operation shape (expected an object with "
        ".gate/.targets, a mapping, or a tuple)",
    )


def validate_circuit(
    operations: Sequence[Any],
    num_qubits: int,
    *,
    max_operations: int = DEFAULT_MAX_CIRCUIT_OPERATIONS,
    raise_on_error: bool = False,
    collect_warnings: bool = True,
) -> ValidationReport:
    """Validates an entire circuit's operations in a single left-to-right pass.

    This is the report-based counterpart to calling
    :func:`validate_gate_qubits`, :func:`validate_controls_targets`, and
    :func:`validate_theta` by hand for every operation: it runs the same
    checks (via :func:`_collect`, so there is no duplicated validation
    logic) but keeps going after a failure, so every problem in the
    circuit is reported at once instead of only the first.

    The pass is ``O(n)`` in the number of operations (each operation is
    inspected exactly once; qubit-usage and gate-count bookkeeping is
    O(1) amortized per operation), plus the ``O(k)`` per-operation cost
    of checking that operation's own ``k`` qubits.

    Args:
        operations: The circuit's operations, in execution order. Each
            element may be an object with ``.gate``/``.targets``
            (optionally ``.controls``/``.theta``), a mapping with the
            equivalent keys, or a ``(gate, targets[, controls[, theta]])``
            tuple -- see :func:`_extract_operation`.
        num_qubits: Size of the circuit's qubit register.
        max_operations: Passed through to :func:`validate_circuit_size`.
        raise_on_error: If ``True``, raise :class:`ValidationError` (via
            :meth:`ValidationReport.raise_if_invalid`) after the full
            pass completes, if any errors were found. If ``False``
            (default), errors are only recorded on the returned report.
        collect_warnings: If ``False``, skip the (slightly more
            expensive) warning heuristics -- unused-qubit detection,
            identity-operation detection, negligible-rotation detection,
            and duplicate-consecutive-gate detection -- and only
            populate ``report.errors``.

    Returns:
        A :class:`ValidationReport` with ``errors``, ``warnings``, and
        ``statistics`` populated. ``statistics`` contains at least:
        ``num_operations``, ``num_qubits``, ``gate_counts`` (a
        ``dict[str, int]`` keyed by normalized gate name),
        ``qubit_usage`` (a list of per-qubit operation counts),
        ``num_errors``, and ``num_warnings``.

    Raises:
        ValidationError: If ``raise_on_error`` is ``True`` and the
            report contains at least one error.
    """
    report = ValidationReport()
    errors = report.errors
    warnings_out = report.warnings

    if not _collect(errors, validate_num_qubits, num_qubits):
        report.statistics = {
            "num_operations": len(operations) if hasattr(operations, "__len__") else 0,
            "num_qubits": num_qubits,
            "gate_counts": {},
            "qubit_usage": [],
            "num_errors": len(errors),
            "num_warnings": len(warnings_out),
        }
        if raise_on_error:
            report.raise_if_invalid()
        return report

    operations = list(operations)
    _collect(errors, validate_circuit_size, len(operations), max_operations)

    if collect_warnings and len(operations) == 0:
        _warn(warnings_out, ValidationCode.EMPTY_CIRCUIT, "The circuit contains no operations.")

    qubit_usage = [0] * num_qubits
    gate_counts: dict[str, int] = {}
    last_index_for_signature: dict[tuple[str, tuple[int, ...], tuple[int, ...]], int] = {}

    for index, op in enumerate(operations):
        try:
            gate, targets, controls, theta = _extract_operation(op, index)
        except (TypeError, ValueError, ValidationError) as exc:
            code = getattr(exc, "code", None) or ValidationCode.MALFORMED_OPERATION
            errors.append(
                ValidationIssue(
                    code=code,
                    severity=Severity.ERROR,
                    message=str(exc),
                    operation_index=index,
                    recommendation=_RECOMMENDATIONS.get(code),
                )
            )
            continue

        label = _gate_label(gate)
        qubit_tuple = tuple(controls) + tuple(targets)

        for qubit_index in qubit_tuple:
            if isinstance(qubit_index, int) and 0 <= qubit_index < num_qubits:
                qubit_usage[qubit_index] += 1

        arity_ok = _collect(
            errors, validate_gate_qubits, gate, targets, controls,
            op_index=index, gate=label, qubits=qubit_tuple,
        )
        _collect(
            errors, validate_controls_targets, controls, targets, num_qubits,
            op_index=index, gate=label, qubits=qubit_tuple,
        )
        if theta is not None:
            _collect(
                errors, validate_theta, theta,
                op_index=index, gate=label, qubits=qubit_tuple,
            )

        try:
            gate_key = _resolve_gate_key(gate)
        except TypeError:
            gate_key = label.upper()
        gate_counts[gate_key] = gate_counts.get(gate_key, 0) + 1

        if collect_warnings and arity_ok:
            if gate_key == "I":
                _warn(
                    warnings_out, ValidationCode.IDENTITY_OPERATION,
                    f"Gate '{label}' at operation #{index} is an identity "
                    "operation and has no effect on the state.",
                    op_index=index, gate=label, qubits=qubit_tuple,
                )
            if (
                theta is not None
                and gate_key in _PARAMETERIZED_GATE_KEYS
                and _is_negligible_angle(theta)
            ):
                _warn(
                    warnings_out, ValidationCode.NEGLIGIBLE_ROTATION,
                    f"Gate '{label}' at operation #{index} has theta="
                    f"{theta!r}, which is a no-op rotation modulo 2*pi.",
                    op_index=index, gate=label, qubits=qubit_tuple,
                )
            if gate_key in _SELF_INVERSE_GATES:
                signature = (gate_key, tuple(sorted(controls)), tuple(sorted(targets)))
                previous_index = last_index_for_signature.get(signature)
                if previous_index == index - 1:
                    _warn(
                        warnings_out, ValidationCode.DUPLICATE_CONSECUTIVE_GATE,
                        f"Gate '{label}' at operation #{index} repeats the "
                        f"identical self-inverse gate from operation "
                        f"#{previous_index} on the same qubit(s); the pair "
                        "cancels out.",
                        op_index=index, gate=label, qubits=qubit_tuple,
                    )
                last_index_for_signature[signature] = index

    if collect_warnings:
        unused_qubits = [q for q, count in enumerate(qubit_usage) if count == 0]
        if unused_qubits:
            _warn(
                warnings_out, ValidationCode.UNUSED_QUBIT,
                f"Qubit(s) {unused_qubits} are never referenced by any "
                "operation in the circuit.",
                qubits=tuple(unused_qubits),
            )

    report.statistics = {
        "num_operations": len(operations),
        "num_qubits": num_qubits,
        "gate_counts": gate_counts,
        "qubit_usage": qubit_usage,
        "num_errors": len(errors),
        "num_warnings": len(warnings_out),
    }

    if raise_on_error:
        report.raise_if_invalid()
    return report


# ==========================================================================
# Utility functions
# ==========================================================================
def is_valid_qubit_index(index: Any, total_qubits: int) -> bool:
    """Non-raising check for whether ``index`` is a valid qubit index.

    Args:
        index: Candidate qubit index.
        total_qubits: Number of qubits in the register.

    Returns:
        ``True`` if :func:`validate_qubit_index` would succeed for these
        arguments, ``False`` otherwise (including for malformed input
        that would raise a ``TypeError``).
    """
    try:
        validate_qubit_index(index, total_qubits)
    except (TypeError, ValueError):
        return False
    return True


def is_unitary(matrix: np.ndarray, tol: float = DEFAULT_TOLERANCE) -> bool:
    """Non-raising check for whether ``matrix`` is unitary.

    A square matrix ``U`` is unitary when ``U @ U.conj().T == I``, i.e.
    its conjugate transpose is also its inverse. Checked numerically
    with :func:`numpy.allclose`.

    Args:
        matrix: Candidate matrix.
        tol: Absolute tolerance passed to :func:`numpy.allclose`.

    Returns:
        ``True`` if ``matrix`` is a square 2D array satisfying
        ``U @ U.conj().T ≈ I`` within ``tol``, ``False`` otherwise.
    """
    matrix = np.asarray(matrix)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        return False

    matrix = matrix.astype(complex)
    identity = np.eye(matrix.shape[0], dtype=complex)
    return bool(np.allclose(matrix @ matrix.conj().T, identity, atol=tol))


def expected_dimension(num_qubits: int) -> int:
    """Returns the Hilbert-space dimension for ``num_qubits`` qubits.

    Args:
        num_qubits: Number of qubits.

    Returns:
        ``2 ** num_qubits``.

    Raises:
        TypeError: If ``num_qubits`` is not an ``int``.
        ValueError: If ``num_qubits`` is not positive.
    """
    if isinstance(num_qubits, bool) or not isinstance(num_qubits, int):
        _fail(
            TypeError,
            ValidationCode.INVALID_NUM_QUBITS_TYPE,
            f"num_qubits must be an int, got {type(num_qubits).__name__}",
        )
    if num_qubits < 1:
        _fail(
            ValueError,
            ValidationCode.INVALID_NUM_QUBITS_RANGE,
            f"num_qubits must be a positive integer, got {num_qubits}",
        )
    return 2 ** num_qubits


# ==========================================================================
# Public API
# ==========================================================================
__all__ = [
    # -- exceptions / data model --------------------------------------------
    "ValidationError",
    "ValidationCode",
    "Severity",
    "ValidationIssue",
    "ValidationReport",
    # -- constants -----------------------------------------------------------
    "MAX_QUBITS",
    "MIN_QUBITS",
    "DEFAULT_TOLERANCE",
    "DEFAULT_MAX_CIRCUIT_OPERATIONS",
    "NEGLIGIBLE_ANGLE_TOLERANCE",
    # -- raising validators (original API, unchanged behavior) --------------
    "validate_num_qubits",
    "validate_qubit_index",
    "validate_qubit_indices",
    "validate_controls_targets",
    "validate_gate_qubits",
    "validate_theta",
    "validate_matrix",
    "validate_circuit_size",
    # -- report-based validation (new) ---------------------------------------
    "validate_circuit",
    # -- extensibility ---------------------------------------------------------
    "register_gate_arity",
    # -- utility functions -----------------------------------------------------
    "is_valid_qubit_index",
    "is_unitary",
    "expected_dimension",
]
