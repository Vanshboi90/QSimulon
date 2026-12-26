"""Tests for simulator/code_generater.py.

Uses real `simulator.circuit.Circuit` objects for every case a real
circuit can actually represent, and a small duck-typed `FakeCircuit`/
`FakeOperation` pair (matching `CodeGenerator`'s documented
`CircuitLike`/`OperationLike` protocols) for cases a real `Circuit`
structurally cannot produce -- an explicit ``MEASURE`` operation, a
missing rotation parameter, or an unknown gate name -- since
`CircuitOperation.__post_init__` and `Circuit._build_operation`
already forbid those at construction time.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Optional

import pytest

from simulator.circuit import Circuit
from simulator.code_generater import (
    CircuitLike,
    CodeGenerationError,
    CodeGenerator,
    DEFAULT_LANGUAGE,
    GeneratedCode,
    SUPPORTED_LANGUAGES,
    generate_code,
)


# ==========================================================================
# Duck-typed test doubles
# ==========================================================================
@dataclass(frozen=True)
class FakeOperation:
    """Minimal `OperationLike` double -- bypasses `CircuitOperation`
    validation on purpose, so tests can construct operations a real
    `Circuit` could never hold (bad gate name, missing theta, ...).
    """

    gate_name: str
    targets: tuple = ()
    controls: tuple = ()
    theta: Optional[float] = None


@dataclass
class FakeCircuit:
    """Minimal `CircuitLike` double."""

    num_qubits: int
    operations: list = field(default_factory=list)


# ==========================================================================
# 1. Empty circuit
# ==========================================================================
def test_empty_circuit() -> None:
    circuit = Circuit(2)
    result = generate_code(circuit)
    assert "QuantumCircuit(2)" in result.code
    assert result.gate_count == 0
    assert result.qubit_count == 2
    assert result.warnings == ()
    assert result.unsupported_operations == ()
    assert result.is_fully_supported is True
    # No stray operation lines after the constructor line.
    lines = result.code.splitlines()
    assert lines == ["from qiskit import QuantumCircuit", "qc = QuantumCircuit(2)"]


# ==========================================================================
# 2-7. Single-qubit non-parameterized gates
# ==========================================================================
@pytest.mark.parametrize(
    "method, expected_call",
    [
        ("h", "qc.h(0)"),
        ("x", "qc.x(0)"),
        ("y", "qc.y(0)"),
        ("z", "qc.z(0)"),
        ("s", "qc.s(0)"),
        ("t", "qc.t(0)"),
    ],
)
def test_single_qubit_gates(method: str, expected_call: str) -> None:
    circuit = Circuit(1)
    getattr(circuit, method)(0)
    result = generate_code(circuit)
    assert expected_call in result.code
    assert result.gate_count == 1
    assert result.is_fully_supported is True


# ==========================================================================
# 8-10. Rotation gates
# ==========================================================================
@pytest.mark.parametrize(
    "method, qiskit_method",
    [("rx", "rx"), ("ry", "ry"), ("rz", "rz")],
)
def test_rotation_gates(method: str, qiskit_method: str) -> None:
    circuit = Circuit(1)
    getattr(circuit, method)(0, 1.5707963267948966)
    result = generate_code(circuit)
    assert f"qc.{qiskit_method}(1.5707963267948966, 0)" in result.code
    assert result.is_fully_supported is True


# ==========================================================================
# 11-13. Multi-qubit gates
# ==========================================================================
def test_cnot_gate() -> None:
    circuit = Circuit(2)
    circuit.cnot(0, 1)
    result = generate_code(circuit)
    assert "qc.cx(0, 1)" in result.code


def test_cz_gate() -> None:
    circuit = Circuit(2)
    circuit.cz(0, 1)
    result = generate_code(circuit)
    assert "qc.cz(0, 1)" in result.code


def test_swap_gate() -> None:
    circuit = Circuit(2)
    circuit.swap(0, 1)
    result = generate_code(circuit)
    assert "qc.swap(0, 1)" in result.code


# ==========================================================================
# 14. Measurement
# ==========================================================================
def test_measurement_via_include_measurement_flag() -> None:
    circuit = Circuit(2)
    circuit.h(0)
    circuit.cnot(0, 1)
    result = generate_code(circuit, include_measurement=True)
    assert result.code.splitlines()[-1] == "qc.measure_all()"


def test_no_measurement_by_default() -> None:
    circuit = Circuit(1)
    circuit.h(0)
    result = generate_code(circuit)
    assert "measure" not in result.code


def test_explicit_measure_operation_via_duck_typed_circuit() -> None:
    fake_circuit = FakeCircuit(
        num_qubits=2,
        operations=[
            FakeOperation(gate_name="H", targets=(0,)),
            FakeOperation(gate_name="MEASURE", targets=(0,)),
            FakeOperation(gate_name="MEASURE", targets=(1,)),
        ],
    )
    result = generate_code(fake_circuit)
    assert "QuantumCircuit(2, 2)" in result.code
    assert "qc.measure(0, 0)" in result.code
    assert "qc.measure(1, 1)" in result.code
    assert result.is_fully_supported is True


# ==========================================================================
# 15-16. Multiple operations / multiple qubits
# ==========================================================================
def test_multiple_operations_multiple_qubits() -> None:
    circuit = Circuit(3)
    circuit.h(0)
    circuit.x(1)
    circuit.cnot(0, 2)
    circuit.rz(1, 0.5)
    result = generate_code(circuit)
    assert result.gate_count == 4
    assert result.qubit_count == 3
    assert "qc.h(0)" in result.code
    assert "qc.x(1)" in result.code
    assert "qc.cx(0, 2)" in result.code
    assert "qc.rz(0.5, 1)" in result.code
    # Order preserved.
    lines = result.code.splitlines()
    op_lines = [ln for ln in lines if ln.startswith("qc.")]
    assert op_lines == ["qc.h(0)", "qc.x(1)", "qc.cx(0, 2)", "qc.rz(0.5, 1)"]


# ==========================================================================
# 17-18. Correct qubit indexing / control-target ordering
# ==========================================================================
def test_correct_qubit_indexing() -> None:
    circuit = Circuit(4)
    circuit.h(3)
    result = generate_code(circuit)
    assert "qc.h(3)" in result.code


def test_control_target_ordering_not_reversed() -> None:
    circuit = Circuit(2)
    circuit.cnot(1, 0)  # control=1, target=0
    result = generate_code(circuit)
    assert "qc.cx(1, 0)" in result.code
    assert "qc.cx(0, 1)" not in result.code


def test_ccx_control_target_ordering() -> None:
    circuit = Circuit(3)
    circuit.ccx(2, 0, 1)  # controls=(2,0), target=1
    result = generate_code(circuit)
    assert "qc.ccx(2, 0, 1)" in result.code


def test_cswap_control_target_ordering() -> None:
    circuit = Circuit(3)
    circuit.cswap(2, 0, 1)  # control=2, targets=(0,1)
    result = generate_code(circuit)
    assert "qc.cswap(2, 0, 1)" in result.code


# ==========================================================================
# 19. Rotation parameter preservation
# ==========================================================================
def test_rotation_parameter_preserved_exactly() -> None:
    circuit = Circuit(1)
    angle = 0.123456789012345
    circuit.rx(0, angle)
    result = generate_code(circuit)
    # Round-trip: the literal in the generated code must eval back to
    # the exact same float.
    line = next(ln for ln in result.code.splitlines() if ln.startswith("qc.rx"))
    literal = line[len("qc.rx(") : line.index(",")]
    assert float(literal) == angle


# ==========================================================================
# 20. Unsupported gate
# ==========================================================================
def test_unsupported_gate_recorded_not_crashed() -> None:
    fake_circuit = FakeCircuit(
        num_qubits=1, operations=[FakeOperation(gate_name="NOT_A_REAL_GATE", targets=(0,))]
    )
    result = generate_code(fake_circuit)
    assert result.is_fully_supported is False
    assert len(result.unsupported_operations) == 1
    assert len(result.warnings) == 1
    assert "NOT_A_REAL_GATE" not in result.code.replace(
        "# Skipped unsupported operation: 'NOT_A_REAL_GATE'", ""
    )
    # Never falsely claims success: the skipped op is marked, not
    # silently rendered as a real qc.<method> call.
    assert "# Skipped unsupported operation" in result.code


def test_unsupported_gate_strict_raises() -> None:
    fake_circuit = FakeCircuit(
        num_qubits=1, operations=[FakeOperation(gate_name="NOT_A_REAL_GATE", targets=(0,))]
    )
    with pytest.raises(CodeGenerationError):
        generate_code(fake_circuit, strict=True)


# ==========================================================================
# 21. Invalid operation
# ==========================================================================
def test_invalid_operation_no_targets_raises() -> None:
    fake_circuit = FakeCircuit(num_qubits=1, operations=[FakeOperation(gate_name="H", targets=())])
    with pytest.raises(CodeGenerationError):
        generate_code(fake_circuit)


def test_invalid_operation_negative_index_raises() -> None:
    fake_circuit = FakeCircuit(
        num_qubits=1, operations=[FakeOperation(gate_name="H", targets=(-1,))]
    )
    with pytest.raises(CodeGenerationError):
        generate_code(fake_circuit)


def test_invalid_operation_bad_gate_name_type_raises() -> None:
    fake_circuit = FakeCircuit(num_qubits=1, operations=[FakeOperation(gate_name="", targets=(0,))])
    with pytest.raises(CodeGenerationError):
        generate_code(fake_circuit)


# ==========================================================================
# 22. Missing rotation parameter
# ==========================================================================
def test_missing_rotation_parameter_raises() -> None:
    fake_circuit = FakeCircuit(
        num_qubits=1, operations=[FakeOperation(gate_name="RX", targets=(0,), theta=None)]
    )
    with pytest.raises(CodeGenerationError):
        generate_code(fake_circuit)


# ==========================================================================
# 23. Deterministic output
# ==========================================================================
def test_deterministic_output() -> None:
    circuit = Circuit(2)
    circuit.h(0)
    circuit.cnot(0, 1)
    result_a = generate_code(circuit)
    result_b = generate_code(circuit)
    assert result_a.code == result_b.code
    assert result_a.to_dict() == result_b.to_dict()


def test_output_has_no_timestamps_or_ids() -> None:
    circuit = Circuit(1)
    circuit.h(0)
    result = generate_code(circuit)
    # Nothing dynamic/non-deterministic should appear in generated code.
    assert "import time" not in result.code
    assert "uuid" not in result.code.lower()
    assert "datetime" not in result.code.lower()


# ==========================================================================
# 24. Generated result serialization
# ==========================================================================
def test_to_dict() -> None:
    circuit = Circuit(2)
    circuit.h(0)
    circuit.cnot(0, 1)
    result = generate_code(circuit)
    data = result.to_dict()
    assert data["code"] == result.code
    assert data["language"] == "python"
    assert data["qubit_count"] == 2
    assert data["gate_count"] == 2
    assert data["warnings"] == []
    assert data["unsupported_operations"] == []
    assert data["is_fully_supported"] is True


def test_to_json_round_trip() -> None:
    circuit = Circuit(2)
    circuit.h(0)
    circuit.cnot(0, 1)
    result = generate_code(circuit)
    json_str = result.to_json()
    parsed = json.loads(json_str)
    assert parsed == result.to_dict()


# ==========================================================================
# 25. Convenience function / class-based API parity
# ==========================================================================
def test_convenience_function_matches_class_api() -> None:
    circuit = Circuit(2)
    circuit.h(0)
    circuit.cnot(0, 1)
    via_function = generate_code(circuit)
    via_class = CodeGenerator().generate(circuit)
    assert via_function.code == via_class.code
    assert via_function.to_dict() == via_class.to_dict()


def test_generator_language_property() -> None:
    generator = CodeGenerator()
    assert generator.language == DEFAULT_LANGUAGE
    assert generator.language in SUPPORTED_LANGUAGES


def test_unsupported_language_raises() -> None:
    with pytest.raises(CodeGenerationError):
        CodeGenerator(language="qsharp")


# ==========================================================================
# Extra: architectural guardrails
# ==========================================================================
def test_generate_does_not_mutate_circuit() -> None:
    circuit = Circuit(2)
    circuit.h(0)
    circuit.cnot(0, 1)
    before = circuit.to_dict()
    generate_code(circuit)
    generate_code(circuit, include_measurement=True)
    after = circuit.to_dict()
    assert before == after


def test_custom_variable_name() -> None:
    circuit = Circuit(1)
    circuit.h(0)
    result = generate_code(circuit, variable_name="circuit_a")
    assert "circuit_a = QuantumCircuit(1)" in result.code
    assert "circuit_a.h(0)" in result.code


def test_generated_code_is_never_executed() -> None:
    """Sanity check that this module never calls exec/eval on its own output."""
    import simulator.code_generater as code_generater_mod

    source = open(code_generater_mod.__file__, encoding="utf-8").read()
    assert "exec(" not in source
    assert "eval(" not in source
    assert "import subprocess" not in source
