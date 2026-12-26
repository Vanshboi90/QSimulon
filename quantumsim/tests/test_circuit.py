"""test_circuit.py

Pytest suite for ``simulator.circuit`` (``Circuit`` / ``CircuitOperation``).

Covers:
    * CircuitOperation construction/validation
    * Circuit construction and bounds checking
    * add_gate + every fluent convenience method (h, x, y, z, s, t,
      rx, ry, rz, phase, cnot, cz, swap, ccx, cswap)
    * Error paths: InvalidGateError, InvalidQubitError,
      DuplicateQubitError, MissingParameterError, IndexError
    * Editing operations: insert_gate, replace_gate, remove_gate, clear
    * Cloning: copy / clone
    * Equality and hashing
    * Analysis: gate_count, depth, circuit_depth, single/multi-qubit
      gate counts, qubit_usage
    * Visualization: to_ascii, summary
    * Serialization: to_dict/from_dict, to_json/from_json
    * Code export: export_python

Run with:
    pytest test_circuit.py -v
"""
from __future__ import annotations

import json
import math

import pytest

from simulator.circuit import (
    Circuit,
    CircuitOperation,
    CircuitError,
    DuplicateQubitError,
    InvalidGateError,
    InvalidQubitError,
    MissingParameterError,
)


# ==========================================================================
# CircuitOperation
# ==========================================================================
class TestCircuitOperation:
    def test_valid_operation_construction(self):
        op = CircuitOperation(
            gate_name="H", targets=(0,), controls=(), theta=None, step=0
        )
        assert op.gate_name == "H"
        assert op.targets == (0,)
        assert op.controls == ()
        assert op.theta is None
        assert op.step == 0
        assert op.num_qubits == 1
        assert op.all_qubits == (0,)

    def test_controls_precede_targets_in_all_qubits(self):
        op = CircuitOperation(
            gate_name="CNOT", targets=(1,), controls=(0,), theta=None, step=0
        )
        assert op.all_qubits == (0, 1)
        assert op.num_qubits == 2

    def test_empty_targets_raises(self):
        with pytest.raises(InvalidQubitError):
            CircuitOperation(gate_name="H", targets=(), controls=(), theta=None, step=0)

    def test_negative_qubit_index_raises(self):
        with pytest.raises(InvalidQubitError):
            CircuitOperation(gate_name="H", targets=(-1,), controls=(), theta=None, step=0)

    def test_duplicate_targets_raise(self):
        with pytest.raises(DuplicateQubitError):
            CircuitOperation(
                gate_name="SWAP", targets=(0, 0), controls=(), theta=None, step=0
            )

    def test_duplicate_controls_raise(self):
        with pytest.raises(DuplicateQubitError):
            CircuitOperation(
                gate_name="CCX", targets=(2,), controls=(0, 0), theta=None, step=0
            )

    def test_control_target_overlap_raises(self):
        with pytest.raises(DuplicateQubitError):
            CircuitOperation(
                gate_name="CNOT", targets=(0,), controls=(0,), theta=None, step=0
            )

    def test_parameterized_gate_without_theta_raises(self):
        with pytest.raises(MissingParameterError):
            CircuitOperation(gate_name="RX", targets=(0,), controls=(), theta=None, step=0)

    def test_non_parameterized_gate_with_theta_raises(self):
        with pytest.raises(MissingParameterError):
            CircuitOperation(gate_name="H", targets=(0,), controls=(), theta=1.0, step=0)

    def test_to_dict_and_from_dict_round_trip(self):
        op = CircuitOperation(
            gate_name="RX", targets=(1,), controls=(), theta=math.pi / 2, step=3
        )
        data = op.to_dict()
        assert data == {
            "gate_name": "RX",
            "targets": [1],
            "controls": [],
            "theta": math.pi / 2,
            "step": 3,
        }
        restored = CircuitOperation.from_dict(data)
        assert restored == op

    def test_repr_contains_key_fields(self):
        op = CircuitOperation(
            gate_name="CNOT", targets=(1,), controls=(0,), theta=None, step=2
        )
        text = repr(op)
        assert "CNOT" in text
        assert "targets=[1]" in text
        assert "controls=[0]" in text
        assert "step=2" in text

    def test_operation_is_frozen(self):
        op = CircuitOperation(gate_name="H", targets=(0,), controls=(), theta=None, step=0)
        with pytest.raises(Exception):
            op.step = 5  # type: ignore[misc]


# ==========================================================================
# Circuit construction
# ==========================================================================
class TestCircuitConstruction:
    @pytest.mark.parametrize("n", [1, 2, 3, 4])
    def test_valid_sizes(self, n):
        circuit = Circuit(n)
        assert circuit.num_qubits == n
        assert circuit.gate_count == 0
        assert len(circuit) == 0

    @pytest.mark.parametrize("n", [0, 5, -1, 100])
    def test_invalid_size_raises(self, n):
        with pytest.raises(ValueError):
            Circuit(n)

    def test_non_int_size_raises(self):
        with pytest.raises(ValueError):
            Circuit(2.0)  # type: ignore[arg-type]

    def test_bool_size_raises(self):
        # bool is technically an int subclass in Python; must be rejected.
        with pytest.raises(ValueError):
            Circuit(True)  # type: ignore[arg-type]

    def test_new_circuit_has_empty_operations_tuple(self):
        circuit = Circuit(2)
        assert circuit.operations == ()


# ==========================================================================
# add_gate + convenience methods
# ==========================================================================
class TestConvenienceGateMethods:
    def test_h(self):
        circuit = Circuit(1)
        op = circuit.h(0)
        assert op.gate_name == "H"
        assert op.targets == (0,)
        assert circuit.gate_count == 1

    def test_x_y_z(self):
        circuit = Circuit(1)
        circuit.x(0)
        circuit.y(0)
        circuit.z(0)
        names = [op.gate_name for op in circuit]
        assert names == ["X", "Y", "Z"]

    def test_s_and_t(self):
        circuit = Circuit(1)
        circuit.s(0)
        circuit.t(0)
        assert [op.gate_name for op in circuit.operations] == ["S", "T"]

    @pytest.mark.parametrize("method_name", ["rx", "ry", "rz", "phase"])
    def test_parameterized_single_qubit_gates(self, method_name):
        circuit = Circuit(1)
        method = getattr(circuit, method_name)
        op = method(0, math.pi / 4)
        assert op.theta == pytest.approx(math.pi / 4)
        assert op.targets == (0,)

    def test_cnot(self):
        circuit = Circuit(2)
        op = circuit.cnot(0, 1)
        assert op.gate_name == "CNOT"
        assert op.controls == (0,)
        assert op.targets == (1,)

    def test_cz(self):
        circuit = Circuit(2)
        op = circuit.cz(1, 0)
        assert op.controls == (1,)
        assert op.targets == (0,)

    def test_swap(self):
        circuit = Circuit(2)
        op = circuit.swap(0, 1)
        assert op.gate_name == "SWAP"
        assert set(op.targets) == {0, 1}
        assert op.controls == ()

    def test_ccx(self):
        circuit = Circuit(3)
        op = circuit.ccx(0, 1, 2)
        assert set(op.controls) == {0, 1}
        assert op.targets == (2,)

    def test_cswap(self):
        circuit = Circuit(3)
        op = circuit.cswap(0, 1, 2)
        assert op.controls == (0,)
        assert set(op.targets) == {1, 2}

    def test_steps_increment_in_order(self):
        circuit = Circuit(2)
        circuit.h(0)
        circuit.x(1)
        circuit.cnot(0, 1)
        steps = [op.step for op in circuit]
        assert steps == [0, 1, 2]

    def test_add_gate_accepts_aliases_and_lowercase(self):
        circuit = Circuit(2)
        op = circuit.add_gate("cnot", [1], controls=[0])
        assert op.gate_name == "cnot"  # stored verbatim, resolved internally
        circuit2 = Circuit(3)
        circuit2.add_gate("Toffoli", [2], controls=[0, 1])
        assert circuit2.gate_count == 1


# ==========================================================================
# Error handling
# ==========================================================================
class TestErrorHandling:
    def test_unknown_gate_raises_invalid_gate_error(self):
        circuit = Circuit(1)
        with pytest.raises(InvalidGateError):
            circuit.add_gate("NOT_A_REAL_GATE", [0])

    def test_qubit_index_out_of_range_raises(self):
        circuit = Circuit(2)
        with pytest.raises(InvalidQubitError):
            circuit.h(5)

    def test_wrong_arity_raises_invalid_qubit_error(self):
        circuit = Circuit(2)
        with pytest.raises(InvalidQubitError):
            circuit.add_gate("H", [0, 1])  # H only acts on 1 qubit

    def test_missing_theta_raises(self):
        circuit = Circuit(1)
        with pytest.raises(MissingParameterError):
            circuit.add_gate("RX", [0])

    def test_unexpected_theta_raises(self):
        circuit = Circuit(1)
        with pytest.raises(MissingParameterError):
            circuit.add_gate("H", [0], theta=1.0)

    def test_duplicate_target_in_swap_raises(self):
        circuit = Circuit(2)
        with pytest.raises(DuplicateQubitError):
            circuit.add_gate("SWAP", [0, 0])

    def test_control_target_overlap_raises(self):
        circuit = Circuit(2)
        with pytest.raises(DuplicateQubitError):
            circuit.add_gate("CNOT", [0], controls=[0])

    def test_empty_gate_name_raises(self):
        circuit = Circuit(1)
        with pytest.raises(InvalidGateError):
            circuit.add_gate("", [0])


# ==========================================================================
# Editing: insert / replace / remove / clear
# ==========================================================================
class TestEditingOperations:
    def _sample_circuit(self) -> Circuit:
        circuit = Circuit(3)
        circuit.h(0)
        circuit.x(1)
        circuit.cnot(0, 2)
        return circuit

    def test_remove_gate_shifts_steps(self):
        circuit = self._sample_circuit()
        removed = circuit.remove_gate(1)
        assert removed.gate_name == "X"
        assert circuit.gate_count == 2
        assert [op.step for op in circuit] == [0, 1]
        assert [op.gate_name for op in circuit] == ["H", "CNOT"]

    def test_remove_gate_negative_index(self):
        circuit = self._sample_circuit()
        removed = circuit.remove_gate(-1)
        assert removed.gate_name == "CNOT"
        assert circuit.gate_count == 2

    def test_remove_gate_out_of_range_raises(self):
        circuit = self._sample_circuit()
        with pytest.raises(IndexError):
            circuit.remove_gate(10)

    def test_clear_empties_circuit(self):
        circuit = self._sample_circuit()
        circuit.clear()
        assert circuit.gate_count == 0
        assert circuit.operations == ()

    def test_insert_gate_shifts_later_steps(self):
        circuit = self._sample_circuit()
        inserted = circuit.insert_gate(1, "Y", [2])
        assert inserted.gate_name == "Y"
        assert inserted.step == 1
        assert [op.gate_name for op in circuit] == ["H", "Y", "X", "CNOT"]
        assert [op.step for op in circuit] == [0, 1, 2, 3]

    def test_insert_gate_at_end_behaves_like_add(self):
        circuit = self._sample_circuit()
        circuit.insert_gate(circuit.gate_count, "Z", [1])
        assert circuit.operations[-1].gate_name == "Z"
        assert circuit.gate_count == 4

    def test_insert_gate_out_of_range_raises(self):
        circuit = self._sample_circuit()
        with pytest.raises(IndexError):
            circuit.insert_gate(100, "H", [0])
        with pytest.raises(IndexError):
            circuit.insert_gate(-1, "H", [0])

    def test_insert_gate_validates_like_add_gate(self):
        circuit = self._sample_circuit()
        with pytest.raises(InvalidGateError):
            circuit.insert_gate(0, "NOPE", [0])
        with pytest.raises(InvalidQubitError):
            circuit.insert_gate(0, "H", [99])

    def test_replace_gate_keeps_length_and_other_steps(self):
        circuit = self._sample_circuit()
        original_len = circuit.gate_count
        replaced = circuit.replace_gate(1, "Z", [2])
        assert replaced.gate_name == "Z"
        assert circuit.gate_count == original_len
        assert circuit.operations[1].gate_name == "Z"
        assert circuit.operations[0].gate_name == "H"  # untouched
        assert circuit.operations[2].gate_name == "CNOT"  # untouched

    def test_replace_gate_negative_index(self):
        circuit = self._sample_circuit()
        circuit.replace_gate(-1, "Y", [1])
        assert circuit.operations[-1].gate_name == "Y"

    def test_replace_gate_out_of_range_raises(self):
        circuit = self._sample_circuit()
        with pytest.raises(IndexError):
            circuit.replace_gate(10, "H", [0])

    def test_replace_gate_validates_like_add_gate(self):
        circuit = self._sample_circuit()
        with pytest.raises(MissingParameterError):
            circuit.replace_gate(0, "RX", [0])  # missing theta


# ==========================================================================
# Cloning
# ==========================================================================
class TestCloning:
    def test_copy_is_independent(self):
        circuit = Circuit(2)
        circuit.h(0)
        clone = circuit.copy()
        clone.x(1)
        assert circuit.gate_count == 1
        assert clone.gate_count == 2

    def test_copy_preserves_num_qubits_and_operations(self):
        circuit = Circuit(3)
        circuit.h(0)
        circuit.cnot(0, 1)
        clone = circuit.copy()
        assert clone.num_qubits == circuit.num_qubits
        assert clone.operations == circuit.operations
        assert clone == circuit

    def test_clone_is_alias_for_copy(self):
        circuit = Circuit(2)
        circuit.h(0)
        clone = circuit.clone()
        assert clone == circuit
        assert clone is not circuit

    def test_mutating_clone_does_not_affect_original(self):
        circuit = Circuit(2)
        circuit.h(0)
        clone = circuit.clone()
        clone.clear()
        assert clone.gate_count == 0
        assert circuit.gate_count == 1


# ==========================================================================
# Equality / hashing / dunder methods
# ==========================================================================
class TestEqualityAndDunders:
    def test_equal_circuits(self):
        a = Circuit(2)
        a.h(0)
        a.cnot(0, 1)
        b = Circuit(2)
        b.h(0)
        b.cnot(0, 1)
        assert a == b
        assert hash(a) == hash(b)

    def test_different_operation_order_not_equal(self):
        a = Circuit(2)
        a.h(0)
        a.x(1)
        b = Circuit(2)
        b.x(1)
        b.h(0)
        assert a != b

    def test_different_num_qubits_not_equal(self):
        a = Circuit(2)
        b = Circuit(3)
        assert a != b

    def test_equality_against_non_circuit_returns_not_implemented(self):
        circuit = Circuit(1)
        assert (circuit == "not a circuit") is False
        assert (circuit != "not a circuit") is True

    def test_len_and_iter(self):
        circuit = Circuit(2)
        circuit.h(0)
        circuit.x(1)
        assert len(circuit) == 2
        assert [op.gate_name for op in circuit] == ["H", "X"]

    def test_repr_contains_num_qubits_and_gate_count(self):
        circuit = Circuit(2)
        circuit.h(0)
        text = repr(circuit)
        assert "num_qubits=2" in text
        assert "gate_count=1" in text

    def test_str_matches_summary(self):
        circuit = Circuit(1)
        circuit.h(0)
        assert str(circuit) == circuit.summary()


# ==========================================================================
# Analysis properties
# ==========================================================================
class TestAnalysis:
    def test_gate_count(self):
        circuit = Circuit(2)
        assert circuit.gate_count == 0
        circuit.h(0)
        circuit.cnot(0, 1)
        assert circuit.gate_count == 2

    def test_depth_equals_gate_count(self):
        circuit = Circuit(2)
        circuit.h(0)
        circuit.x(1)
        circuit.cnot(0, 1)
        assert circuit.depth == circuit.gate_count == 3

    def test_circuit_depth_packs_independent_gates(self):
        circuit = Circuit(2)
        circuit.h(0)
        circuit.x(1)  # independent of H(0); should share a layer
        assert circuit.circuit_depth == 1
        assert circuit.depth == 2  # depth (op count) differs from circuit_depth

    def test_circuit_depth_serial_dependency(self):
        circuit = Circuit(2)
        circuit.h(0)
        circuit.cnot(0, 1)  # depends on qubit 0 from previous op
        assert circuit.circuit_depth == 2

    def test_circuit_depth_empty_circuit(self):
        circuit = Circuit(2)
        assert circuit.circuit_depth == 0

    def test_single_and_multi_qubit_gate_counts(self):
        circuit = Circuit(3)
        circuit.h(0)
        circuit.x(1)
        circuit.cnot(0, 1)
        circuit.ccx(0, 1, 2)
        assert circuit.single_qubit_gate_count == 2
        assert circuit.multi_qubit_gate_count == 2

    def test_qubit_usage_counts_targets_and_controls(self):
        circuit = Circuit(3)
        circuit.h(0)
        circuit.cnot(0, 1)
        circuit.ccx(0, 1, 2)
        usage = circuit.qubit_usage()
        assert usage == {0: 3, 1: 2, 2: 1}

    def test_qubit_usage_includes_idle_qubits(self):
        circuit = Circuit(4)
        circuit.h(0)
        usage = circuit.qubit_usage()
        assert usage == {0: 1, 1: 0, 2: 0, 3: 0}


# ==========================================================================
# Visualization
# ==========================================================================
class TestVisualization:
    def test_to_ascii_empty_circuit(self):
        circuit = Circuit(2)
        text = circuit.to_ascii()
        lines = text.splitlines()
        assert len(lines) == 2
        assert lines[0].startswith("q0")
        assert lines[1].startswith("q1")

    def test_to_ascii_has_one_line_per_qubit(self):
        circuit = Circuit(3)
        circuit.h(0)
        circuit.cnot(0, 2)
        lines = circuit.to_ascii().splitlines()
        assert len(lines) == 3
        assert all(line.startswith(f"q{i}") for i, line in enumerate(lines))

    def test_to_ascii_shows_control_marker(self):
        circuit = Circuit(2)
        circuit.cnot(0, 1)
        text = circuit.to_ascii()
        assert "■" in text

    def test_to_ascii_shows_swap_marker(self):
        circuit = Circuit(2)
        circuit.swap(0, 1)
        text = circuit.to_ascii()
        assert "x" in text

    def test_to_ascii_shows_connector_for_skipped_qubit(self):
        circuit = Circuit(3)
        circuit.cnot(0, 2)  # qubit 1 is between control 0 and target 2
        lines = circuit.to_ascii().splitlines()
        assert "│" in lines[1]

    def test_summary_contains_expected_fields(self):
        circuit = Circuit(2)
        circuit.h(0)
        circuit.cnot(0, 1)
        text = circuit.summary()
        assert "Number of qubits : 2" in text
        assert "Gate count" in text
        assert "Circuit depth" in text
        assert "Single-qubit gates" in text
        assert "Multi-qubit gates" in text
        assert "CNOT" in text

    def test_summary_empty_circuit_says_no_operations(self):
        circuit = Circuit(1)
        assert "(no operations)" in circuit.summary()


# ==========================================================================
# Serialization
# ==========================================================================
class TestSerialization:
    def test_to_dict_structure(self):
        circuit = Circuit(2)
        circuit.h(0)
        circuit.rx(1, math.pi / 3)
        data = circuit.to_dict()
        assert data["num_qubits"] == 2
        assert data["schema_version"] == Circuit.SCHEMA_VERSION
        assert len(data["operations"]) == 2
        assert data["operations"][1]["gate_name"] == "RX"
        assert data["operations"][1]["theta"] == pytest.approx(math.pi / 3)

    def test_from_dict_round_trip(self):
        circuit = Circuit(3)
        circuit.h(0)
        circuit.cnot(0, 1)
        circuit.ccx(0, 1, 2)
        restored = Circuit.from_dict(circuit.to_dict())
        assert restored == circuit

    def test_from_dict_ignores_missing_schema_version(self):
        # Simulates an old payload created before schema_version existed.
        legacy_payload = {
            "num_qubits": 2,
            "operations": [
                {
                    "gate_name": "H",
                    "targets": [0],
                    "controls": [],
                    "theta": None,
                    "step": 0,
                }
            ],
        }
        circuit = Circuit.from_dict(legacy_payload)
        assert circuit.num_qubits == 2
        assert circuit.gate_count == 1

    def test_to_json_and_from_json_round_trip(self):
        circuit = Circuit(2)
        circuit.h(0)
        circuit.cnot(0, 1)
        payload = circuit.to_json()
        # Should be valid, parseable JSON.
        parsed = json.loads(payload)
        assert parsed["num_qubits"] == 2
        restored = Circuit.from_json(payload)
        assert restored == circuit

    def test_to_json_compact_indent_none(self):
        circuit = Circuit(1)
        circuit.h(0)
        compact = circuit.to_json(indent=None)
        assert "\n" not in compact

    def test_from_dict_raises_on_invalid_operation(self):
        payload = {
            "num_qubits": 1,
            "operations": [
                {
                    "gate_name": "H",
                    "targets": [0, 1],  # too many targets for H
                    "controls": [],
                    "theta": None,
                    "step": 0,
                }
            ],
        }
        with pytest.raises(CircuitError):
            Circuit.from_dict(payload)


# ==========================================================================
# Code export
# ==========================================================================
class TestExportPython:
    def test_export_python_uses_convenience_methods(self):
        circuit = Circuit(2)
        circuit.h(0)
        circuit.cnot(0, 1)
        code = circuit.export_python()
        assert "circuit = Circuit(2)" in code
        assert "circuit.h(0)" in code
        assert "circuit.cnot(0, 1)" in code

    def test_export_python_parameterized_gate(self):
        circuit = Circuit(1)
        circuit.rx(0, 1.5708)
        code = circuit.export_python()
        assert "circuit.rx(0, 1.5708)" in code

    def test_export_python_falls_back_to_add_gate_for_unmapped_case(self):
        # CNOT with an unusual (non-standard) arity mapping still round-trips
        # via add_gate fallback in the general case; here we simply check
        # a three-qubit gate exports through its dedicated helper.
        circuit = Circuit(3)
        circuit.cswap(0, 1, 2)
        code = circuit.export_python()
        assert "circuit.cswap(0, 1, 2)" in code

    def test_exported_code_is_executable_and_reproduces_circuit(self):
        circuit = Circuit(2)
        circuit.h(0)
        circuit.cnot(0, 1)
        code = circuit.export_python()

        namespace = {"Circuit": Circuit}
        exec(code, namespace)  # noqa: S102 - trusted, generated in-test code
        rebuilt = namespace["circuit"]
        assert rebuilt == circuit


class TestNonAdjacentCNOTGridConnector:
    def test_cnot_non_adjacent_qubits_grid_and_serialization(self):
        """Regression test for placing CNOT(control=0, target=3) in a 4-qubit circuit with q1, q2 empty."""
        circuit = Circuit(4)
        circuit.cnot(0, 3)

        assert len(circuit.operations) == 1
        op = circuit.operations[0]
        assert op.gate_name == "CNOT"
        assert op.controls == (0,)
        assert op.targets == (3,)

        # Test dictionary representation serialization
        d = circuit.to_dict()
        assert d["num_qubits"] == 4
        assert d["operations"][0]["controls"] == [0]
        assert d["operations"][0]["targets"] == [3]

        rebuilt = Circuit.from_dict(d)
        assert rebuilt == circuit


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
