"""simulator/code_generater.py — Circuit-to-code export layer for QuantumSim.

NOTE ON THE FILENAME: this module is intentionally named
``code_generater.py`` (not ``code_generator.py``) to match the current
project layout. Do not rename it without a strong technical reason --
other modules/imports may already depend on this exact path.

This module is QuantumSim's CODE-GENERATION layer. It does not
simulate circuits, compute a statevector or probabilities, validate a
circuit, optimize a circuit, or talk to an AI provider -- it *reads*
an already-built circuit description (`simulator.circuit.Circuit`, or
any object exposing the same ``num_qubits`` / ``operations`` shape)
and renders it as readable, deterministic, third-party-library-style
source code (currently Qiskit-flavored Python) for display in the
"Generated Code" panel of the frontend and/or export/download.

Why this is not the same as `Circuit.export_python`
-----------------------------------------------------
`Circuit.export_python` (see ``circuit.py``) already exists, but it
re-creates the circuit using QuantumSim's *own* fluent API
(``circuit.h(0)``, ``circuit.cnot(0, 1)``, ...) -- it is a
serialization format for round-tripping a `Circuit`, not a
general-purpose export to an external quantum-computing library. This
module is a separate, complementary concern: translating the same
operation sequence into code written against a real third-party
circuit-building API (Qiskit's ``QuantumCircuit`` today; see
`SUPPORTED_LANGUAGES` for how another target could be added later).
Neither module calls the other.

Architecture
------------
::

    Circuit / structured operations
            |
            v
    CodeGenerator.generate()
            |
            v
    GeneratedCode  (code, language, qubit_count, gate_count,
                     warnings, unsupported_operations)
            |
            v
    Flask export endpoint / React "Generated Code" panel

This module never imports `simulator.analyzer`, `simulator.validator`,
`simulator.optimizer`, or `simulator.health_report`, never runs any
gate against a `StateVector`, and never executes (``exec``/``eval``/
``subprocess``) the code it produces -- it only ever returns text.

Gate-name resolution
---------------------
Canonical gate names and aliases are resolved using the *same* lookup
tables `simulator.gates` already defines (`ALIASES`,
`PARAMETERIZED_ALIASES`, `GATE_REGISTRY`,
`PARAMETERIZED_GATE_BUILDERS`) -- this module never re-implements or
forks that alias table; it only decides how each *already-resolved*
canonical gate name is rendered as a line of target-language code.

Measurement
------------
`simulator.circuit.Circuit` has no built-in representation for a
measurement operation -- ``measurement.py`` documents that
measurement is applied directly to a `StateVector` after simulation,
never recorded as a `CircuitOperation` on a `Circuit`. Rather than
inventing a new circuit-level measurement format, this module offers
two, non-conflicting ways to reflect measurement in generated code
without changing `Circuit` at all:

    1. ``CodeGenerator.generate(circuit, include_measurement=True)``
       appends a trailing ``qc.measure_all()`` -- a generation-time
       rendering choice, not a stored circuit operation.
    2. If the caller passes a duck-typed operation sequence (not a
       `Circuit`) that already contains an operation whose gate name
       canonicalizes to ``"MEASURE"``/``"M"`` (e.g. from a frontend
       circuit builder that models measurement differently), each
       such operation is rendered as ``qc.measure(target, target)``
       -- the conventional 1:1 qubit-to-classical-bit mapping.

A `Circuit` built via `Circuit.add_gate`/the fluent gate methods can
never actually contain a ``MEASURE`` operation (`simulator.gates` has
no such entry, so `Circuit` would raise `InvalidGateError` first), so
path 2 only matters for non-`Circuit` duck-typed input.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Protocol, Sequence, runtime_checkable

from simulator.gates import (
    ALIASES,
    GATE_REGISTRY,
    PARAMETERIZED_ALIASES,
    PARAMETERIZED_GATE_BUILDERS,
)

__all__ = [
    "CodeGenerator",
    "GeneratedCode",
    "CodeGenerationError",
    "generate_code",
    "SUPPORTED_LANGUAGES",
    "DEFAULT_LANGUAGE",
]

#: Language identifier stamped on every `GeneratedCode.language` today.
#: Kept as a module-level constant (rather than a hard-coded literal
#: scattered through the module) so a second backend can be added
#: later by extending `SUPPORTED_LANGUAGES` and `CodeGenerator`
#: without touching every call site.
DEFAULT_LANGUAGE = "python"

#: Every language `CodeGenerator` currently knows how to produce.
#: Deliberately a single entry for now -- see the module docstring
#: ("SCOPE") for why other backends (OpenQASM, Cirq, ...) are left for
#: a later iteration.
SUPPORTED_LANGUAGES: frozenset[str] = frozenset({DEFAULT_LANGUAGE})

#: Gate-name spellings this module treats as a measurement instruction.
#: Not part of `simulator.gates` (measurement is not a unitary gate),
#: so resolved independently -- see the module docstring.
_MEASURE_NAMES: frozenset[str] = frozenset({"MEASURE", "M"})


# ==========================================================================
# Exceptions
# ==========================================================================
class CodeGenerationError(Exception):
    """Raised for a genuine code-generation problem.

    Reserved for structurally broken input that would force this
    module to either guess at the caller's intent or emit code that
    misrepresents the circuit -- e.g. an operation with no target
    qubits, or a rotation gate missing its required angle. Never
    raised merely because a *recognized-but-untranslatable* gate was
    encountered; that case is non-fatal (see `GeneratedCode.warnings`
    / `unsupported_operations`).
    """


# ==========================================================================
# Structural protocols (duck typing, mirroring metrics.py's convention)
# ==========================================================================
@runtime_checkable
class OperationLike(Protocol):
    """Structural shape accepted for a single circuit operation.

    Matches `simulator.circuit.CircuitOperation` without importing it,
    and is deliberately permissive enough to also accept a lightweight
    test double (e.g. a `MEASURE` pseudo-operation `Circuit` itself
    could never hold) -- see the module docstring's "Measurement"
    section.
    """

    gate_name: str
    targets: Sequence[int]
    controls: Sequence[int]
    theta: Optional[float]


class CircuitLike(Protocol):
    """Structural shape accepted by `CodeGenerator.generate`.

    Any object exposing `num_qubits` and an iterable `operations` of
    `OperationLike` entries satisfies this -- in particular
    `simulator.circuit.Circuit` -- without this module needing to
    import that class.
    """

    num_qubits: int
    operations: Iterable[Any]


# ==========================================================================
# Result model
# ==========================================================================
@dataclass(frozen=True)
class GeneratedCode:
    """Immutable, JSON-serializable result of `CodeGenerator.generate`.

    Attributes:
        code: The generated source code.
        language: One of `SUPPORTED_LANGUAGES` (currently always
            ``"python"``).
        qubit_count: Size of the input circuit's qubit register.
        gate_count: Total number of operations in the input circuit
            (supported and unsupported alike -- a structural fact
            about the circuit, not about what this module managed to
            translate).
        warnings: Human-readable notes about anything that affected
            code generation (e.g. an operation that could not be
            translated). Empty when generation was fully clean.
        unsupported_operations: Short descriptions of operations that
            were recognized as structurally valid but could not be
            rendered in `language`, and were therefore omitted from
            `code` (replaced with a comment marker). Empty when every
            operation was translated.
    """

    code: str
    language: str
    qubit_count: int
    gate_count: int
    warnings: tuple[str, ...] = ()
    unsupported_operations: tuple[str, ...] = ()

    @property
    def is_fully_supported(self) -> bool:
        """bool: Whether every operation in the circuit was translated."""
        return not self.unsupported_operations

    def to_dict(self) -> dict[str, Any]:
        """Serializes this result to a JSON-safe dict.

        Matches the shape a Flask ``POST /api/code/generate`` endpoint
        can return directly::

            {
                "code": "...",
                "language": "python",
                "qubit_count": 2,
                "gate_count": 2,
                "warnings": [],
                "unsupported_operations": [],
                "is_fully_supported": true,
            }
        """
        return {
            "code": self.code,
            "language": self.language,
            "qubit_count": self.qubit_count,
            "gate_count": self.gate_count,
            "warnings": list(self.warnings),
            "unsupported_operations": list(self.unsupported_operations),
            "is_fully_supported": self.is_fully_supported,
        }

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        """Serializes this result to a JSON string. See `to_dict`."""
        return json.dumps(self.to_dict(), indent=indent)


# ==========================================================================
# Gate -> Qiskit rendering tables
# ==========================================================================
#: Canonical (post-alias-resolution) single-target, non-parameterized
#: gate names -> the `QuantumCircuit` method that applies them.
_SINGLE_QUBIT_METHODS: dict[str, str] = {
    "I": "id",
    "X": "x",
    "Y": "y",
    "Z": "z",
    "H": "h",
    "S": "s",
    "SDG": "sdg",
    "T": "t",
    "TDG": "tdg",
}

#: Canonical parameterized, single-target gate names -> method name.
#: ``theta`` is always the first positional argument, matching
#: Qiskit's ``QuantumCircuit.rx(theta, qubit)``-style signatures.
_ROTATION_METHODS: dict[str, str] = {
    "RX": "rx",
    "RY": "ry",
    "RZ": "rz",
    "PHASE": "p",
}

#: Canonical two-qubit, one-control/one-target gate names -> method
#: name. Rendered as ``qc.<method>(control, target)``.
_CONTROLLED_METHODS: dict[str, str] = {
    "CNOT": "cx",
    "CZ": "cz",
}

#: Canonical three-qubit gate names -> (method name, arity shape).
_CCX_NAMES: frozenset[str] = frozenset({"CCX"})
_CSWAP_NAMES: frozenset[str] = frozenset({"CSWAP"})


def _canonical_gate_key(gate_name: str) -> tuple[str, Optional[bool]]:
    """Resolves ``gate_name`` the same way `simulator.gates.get_gate` does.

    Reuses `simulator.gates`'s own alias tables rather than forking
    them, so this module's notion of "what CNOT means" can never
    silently drift from the rest of QuantumSim.

    Args:
        gate_name: Raw gate name/alias as stored on an operation.

    Returns:
        A ``(canonical_key, is_parameterized)`` tuple. ``is_parameterized``
        is ``True``/``False`` for a name `simulator.gates` recognizes,
        or ``None`` if the name is not a known unitary gate at all
        (e.g. ``"MEASURE"``, or a genuine typo).
    """
    key = gate_name.strip().upper()

    parameterized_key = PARAMETERIZED_ALIASES.get(key, key)
    if parameterized_key in PARAMETERIZED_GATE_BUILDERS:
        return parameterized_key, True

    fixed_key = ALIASES.get(key, key)
    if fixed_key in GATE_REGISTRY:
        return fixed_key, False

    return key, None


def _format_theta(theta: float) -> str:
    """Renders a rotation angle as a deterministic Python literal.

    Args:
        theta: The angle, in radians.

    Returns:
        A short, deterministic ``repr``-style string. Uses `repr` (not
        an f-string rounding) so the emitted literal round-trips to
        the exact same float -- code generation must never lose
        precision on the caller's original parameter.
    """
    return repr(float(theta))


# ==========================================================================
# CodeGenerator
# ==========================================================================
class CodeGenerator:
    """Translates a QuantumSim circuit description into source code.

    Stateless and side-effect-free: construct once and reuse across
    many circuits, or construct a new instance per call -- both are
    equivalent. `generate` never mutates the `circuit` it is given.
    """

    def __init__(self, *, language: str = DEFAULT_LANGUAGE) -> None:
        """Initializes the generator.

        Args:
            language: Target language/backend identifier. Must be one
                of `SUPPORTED_LANGUAGES`.

        Raises:
            CodeGenerationError: If `language` is not supported.
        """
        if language not in SUPPORTED_LANGUAGES:
            raise CodeGenerationError(
                f"Unsupported language {language!r}. Supported: "
                f"{sorted(SUPPORTED_LANGUAGES)}."
            )
        self._language = language

    @property
    def language(self) -> str:
        """str: The target language this generator produces."""
        return self._language

    # ----------------------------------------------------------------
    # Public API
    # ----------------------------------------------------------------
    def generate(
        self,
        circuit: CircuitLike,
        *,
        include_measurement: bool = False,
        strict: bool = False,
        variable_name: str = "qc",
    ) -> GeneratedCode:
        """Generates source code for ``circuit``.

        Args:
            circuit: A circuit-like object exposing `num_qubits` and
                an iterable `operations` of `OperationLike` entries
                (in particular, any `simulator.circuit.Circuit`).
                Never mutated.
            include_measurement: If ``True``, appends a trailing
                ``qc.measure_all()`` line. Does not require -- and
                does not inspect -- any measurement representation on
                `circuit` itself; see the module docstring.
            strict: If ``True``, raise `CodeGenerationError` on the
                first operation that cannot be translated instead of
                recording it in `GeneratedCode.warnings` /
                `unsupported_operations` and continuing.
            variable_name: Identifier used for the generated circuit
                object. Defaults to ``"qc"`` to match the example in
                the project's code-generation spec.

        Returns:
            A `GeneratedCode` describing the translated circuit.

        Raises:
            CodeGenerationError: If an operation is structurally
                invalid (no target qubits, or a rotation gate missing
                its angle), or -- only when `strict` is ``True`` -- if
                an operation cannot be translated at all.
        """
        num_qubits = circuit.num_qubits
        operations = list(circuit.operations)

        needs_classical_register = any(
            _canonical_gate_key(op.gate_name)[0] in _MEASURE_NAMES for op in operations
        )

        lines: list[str] = ["from qiskit import QuantumCircuit"]
        if needs_classical_register:
            lines.append(f"{variable_name} = QuantumCircuit({num_qubits}, {num_qubits})")
        else:
            lines.append(f"{variable_name} = QuantumCircuit({num_qubits})")

        warnings: list[str] = []
        unsupported: list[str] = []

        for index, op in enumerate(operations):
            try:
                rendered = self._render_operation(op, variable_name)
            except _UnsupportedOperation as exc:
                description = (
                    f"Operation {index} ({op.gate_name!r} on "
                    f"targets={list(op.targets)}): {exc}"
                )
                if strict:
                    raise CodeGenerationError(description) from exc
                unsupported.append(description)
                warnings.append(
                    f"Skipped unsupported operation {index} "
                    f"({op.gate_name!r}): {exc}"
                )
                lines.append(f"# Skipped unsupported operation: {op.gate_name!r}")
                continue
            if rendered is not None:
                lines.append(rendered)

        if include_measurement:
            lines.append(f"{variable_name}.measure_all()")

        code = "\n".join(lines)
        return GeneratedCode(
            code=code,
            language=self._language,
            qubit_count=num_qubits,
            gate_count=len(operations),
            warnings=tuple(warnings),
            unsupported_operations=tuple(unsupported),
        )

    # ----------------------------------------------------------------
    # Per-operation rendering
    # ----------------------------------------------------------------
    def _render_operation(self, op: OperationLike, variable_name: str) -> Optional[str]:
        """Renders a single operation as one line of target-language code.

        Args:
            op: The operation to render.
            variable_name: Identifier of the generated circuit object.

        Returns:
            A single line of source code.

        Raises:
            CodeGenerationError: If `op` is structurally invalid (see
                `generate`'s docstring).
            _UnsupportedOperation: If `op`'s gate name is recognized
                as *not* a measurement and not a known unitary gate,
                or is a unitary gate this module has no rendering rule
                for yet. Caught by `generate`.
        """
        gate_name = getattr(op, "gate_name", None)
        if not isinstance(gate_name, str) or not gate_name.strip():
            raise CodeGenerationError(
                f"Operation has an invalid gate_name: {gate_name!r}."
            )

        targets = tuple(getattr(op, "targets", ()) or ())
        controls = tuple(getattr(op, "controls", ()) or ())
        theta = getattr(op, "theta", None)

        if not targets:
            raise CodeGenerationError(
                f"Operation {gate_name!r} has no target qubits; cannot "
                "generate code for it."
            )
        if any(index < 0 for index in (*targets, *controls)):
            raise CodeGenerationError(
                f"Operation {gate_name!r} has a negative qubit index "
                f"(targets={list(targets)}, controls={list(controls)})."
            )

        canonical, is_parameterized = _canonical_gate_key(gate_name)

        if canonical in _MEASURE_NAMES:
            return "\n".join(
                f"{variable_name}.measure({t}, {t})" for t in targets
            )

        if is_parameterized is None:
            raise _UnsupportedOperation(
                f"gate {gate_name!r} is not a recognized QuantumSim gate."
            )

        if is_parameterized:
            if theta is None:
                raise CodeGenerationError(
                    f"Rotation gate {gate_name!r} is missing its required "
                    "'theta' parameter; cannot generate code for it."
                )
            if canonical not in _ROTATION_METHODS:
                raise _UnsupportedOperation(
                    f"parameterized gate {canonical!r} has no Qiskit "
                    "rendering rule yet."
                )
            method = _ROTATION_METHODS[canonical]
            return f"{variable_name}.{method}({_format_theta(theta)}, {targets[0]})"

        if canonical in _SINGLE_QUBIT_METHODS and not controls and len(targets) == 1:
            method = _SINGLE_QUBIT_METHODS[canonical]
            return f"{variable_name}.{method}({targets[0]})"

        if canonical in _CONTROLLED_METHODS and len(controls) == 1 and len(targets) == 1:
            method = _CONTROLLED_METHODS[canonical]
            return f"{variable_name}.{method}({controls[0]}, {targets[0]})"

        if canonical == "SWAP" and not controls and len(targets) == 2:
            return f"{variable_name}.swap({targets[0]}, {targets[1]})"

        if canonical in _CCX_NAMES and len(controls) == 2 and len(targets) == 1:
            return (
                f"{variable_name}.ccx({controls[0]}, {controls[1]}, "
                f"{targets[0]})"
            )

        if canonical in _CSWAP_NAMES and len(controls) == 1 and len(targets) == 2:
            return (
                f"{variable_name}.cswap({controls[0]}, {targets[0]}, "
                f"{targets[1]})"
            )

        # Recognized gate, but this qubit-count/control shape has no
        # rendering rule -- e.g. a 2-target "H" would indicate a
        # structural mismatch upstream, not something safe to guess at.
        raise _UnsupportedOperation(
            f"gate {canonical!r} with targets={list(targets)}, "
            f"controls={list(controls)} has no Qiskit rendering rule."
        )


class _UnsupportedOperation(Exception):
    """Internal-only: signals a non-fatal, recognized-but-untranslatable op.

    Never raised to callers of `CodeGenerator.generate` -- caught
    there and converted into a `GeneratedCode.warnings` /
    `unsupported_operations` entry (or, if `strict=True`, re-raised as
    a `CodeGenerationError`).
    """


# ==========================================================================
# Module-level convenience function
# ==========================================================================
def generate_code(
    circuit: CircuitLike,
    *,
    language: str = DEFAULT_LANGUAGE,
    include_measurement: bool = False,
    strict: bool = False,
    variable_name: str = "qc",
) -> GeneratedCode:
    """Convenience wrapper: builds a default `CodeGenerator` and calls it.

    Equivalent to ``CodeGenerator(language=language).generate(circuit,
    include_measurement=include_measurement, strict=strict,
    variable_name=variable_name)``.

    Args:
        circuit: See `CodeGenerator.generate`.
        language: Target language. Must be one of `SUPPORTED_LANGUAGES`.
        include_measurement: See `CodeGenerator.generate`.
        strict: See `CodeGenerator.generate`.
        variable_name: See `CodeGenerator.generate`.

    Returns:
        A populated `GeneratedCode`.
    """
    return CodeGenerator(language=language).generate(
        circuit,
        include_measurement=include_measurement,
        strict=strict,
        variable_name=variable_name,
    )
