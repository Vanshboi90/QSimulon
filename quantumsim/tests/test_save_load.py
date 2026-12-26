"""tests/test_save_load.py

Test suite for simulator.save_load.
"""
from __future__ import annotations

import json
import math

import pytest

from simulator.circuit import Circuit
from simulator.save_load import (
    InvalidCircuitDataError,
    SaveLoadError,
    UnsupportedSchemaVersionError,
    circuit_from_dict,
    circuit_to_dict,
    load_circuit,
    load_circuit_json,
    save_circuit,
    save_circuit_json,
)


# ==========================================================================
# Helpers
# ==========================================================================
def _bell_circuit() -> Circuit:
    circuit = Circuit(2)
    circuit.h(0)
    circuit.cnot(0, 1)
    return circuit


def _multi_gate_circuit() -> Circuit:
    circuit = Circuit(3)
    circuit.h(0)
    circuit.x(1)
    circuit.y(2)
    circuit.z(0)
    circuit.rx(1, math.pi / 2)
    circuit.ry(2, 1.23456789)
    circuit.rz(0, math.pi)
    circuit.phase(1, 0.5)
    circuit.cnot(0, 1)
    circuit.cz(1, 2)
    circuit.swap(0, 2)
    return circuit


def _minimal_circuit() -> Circuit:
    circuit = Circuit(1)
    circuit.h(0)
    return circuit


# ==========================================================================
# Basic save/load round-trip via dict
# ==========================================================================
class TestBasicRoundTrip:
    def test_minimal_single_gate_circuit(self):
        original = _minimal_circuit()
        loaded = circuit_from_dict(circuit_to_dict(original))
        assert loaded.to_dict() == original.to_dict()

    @pytest.mark.parametrize("gate", ["h", "x", "y", "z", "s", "t"])
    def test_single_qubit_gates(self, gate):
        circuit = Circuit(1)
        getattr(circuit, gate)(0)
        loaded = circuit_from_dict(circuit_to_dict(circuit))
        assert loaded.to_dict() == circuit.to_dict()

    @pytest.mark.parametrize("method", ["rx", "ry", "rz", "phase"])
    def test_parameterized_gates(self, method):
        circuit = Circuit(1)
        getattr(circuit, method)(0, 1.5707963267948966)
        loaded = circuit_from_dict(circuit_to_dict(circuit))
        assert loaded.to_dict() == circuit.to_dict()
        # Ensure the exact float survives, not a rounded approximation.
        assert loaded.operations[0].theta == 1.5707963267948966

    def test_cnot(self):
        circuit = Circuit(2)
        circuit.cnot(0, 1)
        loaded = circuit_from_dict(circuit_to_dict(circuit))
        assert loaded.to_dict() == circuit.to_dict()

    def test_cz(self):
        circuit = Circuit(2)
        circuit.cz(0, 1)
        loaded = circuit_from_dict(circuit_to_dict(circuit))
        assert loaded.to_dict() == circuit.to_dict()

    def test_swap(self):
        circuit = Circuit(2)
        circuit.swap(0, 1)
        loaded = circuit_from_dict(circuit_to_dict(circuit))
        assert loaded.to_dict() == circuit.to_dict()

    def test_ccx_and_cswap(self):
        circuit = Circuit(3)
        circuit.ccx(0, 1, 2)
        circuit.cswap(0, 1, 2)
        loaded = circuit_from_dict(circuit_to_dict(circuit))
        assert loaded.to_dict() == circuit.to_dict()

    def test_multi_gate_multi_qubit_circuit(self):
        original = _multi_gate_circuit()
        loaded = circuit_from_dict(circuit_to_dict(original))
        assert loaded.to_dict() == original.to_dict()

    def test_bell_pair(self):
        original = _bell_circuit()
        loaded = circuit_from_dict(circuit_to_dict(original))
        assert loaded.to_dict() == original.to_dict()
        assert loaded is not original


# ==========================================================================
# Full round trip: Circuit -> dict -> JSON -> dict -> Circuit
# ==========================================================================
class TestFullRoundTrip:
    def test_dict_json_dict_circuit(self):
        original = _multi_gate_circuit()

        as_dict = circuit_to_dict(original)
        as_json = json.dumps(as_dict)
        back_to_dict = json.loads(as_json)
        loaded = circuit_from_dict(back_to_dict)

        assert loaded.to_dict() == original.to_dict()
        assert loaded is not original

    def test_save_circuit_json_and_load_circuit_json(self):
        original = _multi_gate_circuit()
        text = save_circuit_json(original)
        loaded = load_circuit_json(text)
        assert loaded.to_dict() == original.to_dict()

    def test_theta_precision_survives_full_round_trip(self):
        circuit = Circuit(1)
        circuit.rx(0, 1.5707963267948966)
        text = save_circuit_json(circuit)
        loaded = load_circuit_json(text)
        assert loaded.operations[0].theta == 1.5707963267948966
        assert "1.5707963267948966" in text


# ==========================================================================
# File operations
# ==========================================================================
class TestFileOperations:
    def test_save_and_load_file(self, tmp_path):
        original = _bell_circuit()
        path = tmp_path / "bell.json"
        save_circuit(original, path)

        assert path.exists()
        loaded = load_circuit(path)
        assert loaded.to_dict() == original.to_dict()

    def test_save_accepts_str_path(self, tmp_path):
        original = _minimal_circuit()
        path = str(tmp_path / "minimal.json")
        save_circuit(original, path)
        loaded = load_circuit(path)
        assert loaded.to_dict() == original.to_dict()

    def test_file_is_utf8(self, tmp_path):
        original = _multi_gate_circuit()
        path = tmp_path / "utf8.json"
        save_circuit(original, path)
        # Should decode cleanly as UTF-8.
        content = path.read_bytes().decode("utf-8")
        assert "schema_version" in content

    def test_load_nonexistent_file_raises_save_load_error(self, tmp_path):
        missing = tmp_path / "does_not_exist.json"
        with pytest.raises(SaveLoadError):
            load_circuit(missing)

    def test_load_invalid_json_raises_invalid_circuit_data_error(self, tmp_path):
        path = tmp_path / "broken.json"
        path.write_text("{not valid json", encoding="utf-8")
        with pytest.raises(InvalidCircuitDataError):
            load_circuit(path)

    def test_load_circuit_json_invalid_json_string(self):
        with pytest.raises(InvalidCircuitDataError):
            load_circuit_json("not json at all {{{")

    def test_save_creates_human_readable_indented_json(self, tmp_path):
        original = _bell_circuit()
        path = tmp_path / "bell_pretty.json"
        save_circuit(original, path)
        content = path.read_text(encoding="utf-8")
        assert "\n" in content
        assert content.count("  ") > 0


# ==========================================================================
# Validation
# ==========================================================================
class TestValidation:
    def test_missing_schema_version(self):
        data = {"num_qubits": 1, "operations": []}
        with pytest.raises(InvalidCircuitDataError):
            circuit_from_dict(data)

    def test_unsupported_schema_version(self):
        data = {"schema_version": 999, "num_qubits": 1, "operations": []}
        with pytest.raises(UnsupportedSchemaVersionError):
            circuit_from_dict(data)

    def test_unsupported_schema_version_is_invalid_circuit_data_error(self):
        data = {"schema_version": 999, "num_qubits": 1, "operations": []}
        with pytest.raises(InvalidCircuitDataError):
            circuit_from_dict(data)

    def test_missing_num_qubits(self):
        data = {"schema_version": 1, "operations": []}
        with pytest.raises(InvalidCircuitDataError):
            circuit_from_dict(data)

    def test_invalid_num_qubits_type(self):
        data = {"schema_version": 1, "num_qubits": "two", "operations": []}
        with pytest.raises(InvalidCircuitDataError):
            circuit_from_dict(data)

    def test_invalid_num_qubits_range(self):
        data = {"schema_version": 1, "num_qubits": 0, "operations": []}
        with pytest.raises(InvalidCircuitDataError):
            circuit_from_dict(data)

    def test_invalid_num_qubits_too_large(self):
        data = {"schema_version": 1, "num_qubits": 5, "operations": []}
        with pytest.raises(InvalidCircuitDataError):
            circuit_from_dict(data)

    def test_missing_operations(self):
        data = {"schema_version": 1, "num_qubits": 1}
        with pytest.raises(InvalidCircuitDataError):
            circuit_from_dict(data)

    def test_operations_not_a_list(self):
        data = {"schema_version": 1, "num_qubits": 1, "operations": "nope"}
        with pytest.raises(InvalidCircuitDataError):
            circuit_from_dict(data)

    def test_malformed_operation_not_a_mapping(self):
        data = {"schema_version": 1, "num_qubits": 1, "operations": ["H"]}
        with pytest.raises(InvalidCircuitDataError):
            circuit_from_dict(data)

    def test_operation_missing_gate_name(self):
        data = {
            "schema_version": 1,
            "num_qubits": 1,
            "operations": [{"targets": [0]}],
        }
        with pytest.raises(InvalidCircuitDataError):
            circuit_from_dict(data)

    def test_operation_missing_targets(self):
        data = {
            "schema_version": 1,
            "num_qubits": 1,
            "operations": [{"gate_name": "H"}],
        }
        with pytest.raises(InvalidCircuitDataError):
            circuit_from_dict(data)

    def test_invalid_gate_name(self):
        data = {
            "schema_version": 1,
            "num_qubits": 1,
            "operations": [{"gate_name": "NOT_A_REAL_GATE", "targets": [0]}],
        }
        with pytest.raises(InvalidCircuitDataError):
            circuit_from_dict(data)

    def test_invalid_target_out_of_range(self):
        data = {
            "schema_version": 1,
            "num_qubits": 1,
            "operations": [{"gate_name": "H", "targets": [5]}],
        }
        with pytest.raises(InvalidCircuitDataError):
            circuit_from_dict(data)

    def test_invalid_target_wrong_type(self):
        data = {
            "schema_version": 1,
            "num_qubits": 1,
            "operations": [{"gate_name": "H", "targets": ["zero"]}],
        }
        with pytest.raises(InvalidCircuitDataError):
            circuit_from_dict(data)

    def test_invalid_control_out_of_range(self):
        data = {
            "schema_version": 1,
            "num_qubits": 2,
            "operations": [
                {"gate_name": "CNOT", "targets": [1], "controls": [9]}
            ],
        }
        with pytest.raises(InvalidCircuitDataError):
            circuit_from_dict(data)

    def test_missing_theta_for_parameterized_gate(self):
        data = {
            "schema_version": 1,
            "num_qubits": 1,
            "operations": [{"gate_name": "RX", "targets": [0]}],
        }
        with pytest.raises(InvalidCircuitDataError):
            circuit_from_dict(data)

    def test_unexpected_theta_for_non_parameterized_gate(self):
        data = {
            "schema_version": 1,
            "num_qubits": 1,
            "operations": [{"gate_name": "H", "targets": [0], "theta": 1.0}],
        }
        with pytest.raises(InvalidCircuitDataError):
            circuit_from_dict(data)

    def test_theta_wrong_type(self):
        data = {
            "schema_version": 1,
            "num_qubits": 1,
            "operations": [{"gate_name": "RX", "targets": [0], "theta": "pi"}],
        }
        with pytest.raises(InvalidCircuitDataError):
            circuit_from_dict(data)

    def test_data_not_a_mapping(self):
        with pytest.raises(InvalidCircuitDataError):
            circuit_from_dict(["not", "a", "mapping"])  # type: ignore[arg-type]

    def test_circuit_to_dict_rejects_non_circuit(self):
        with pytest.raises(InvalidCircuitDataError):
            circuit_to_dict("not a circuit")  # type: ignore[arg-type]

    def test_duplicate_target_qubit(self):
        data = {
            "schema_version": 1,
            "num_qubits": 2,
            "operations": [{"gate_name": "SWAP", "targets": [0, 0]}],
        }
        with pytest.raises(InvalidCircuitDataError):
            circuit_from_dict(data)

    def test_bool_schema_version_is_rejected(self):
        # bool is a subclass of int in Python; must not be accepted as a
        # valid schema_version even though `True == 1`.
        data = {"schema_version": True, "num_qubits": 1, "operations": []}
        with pytest.raises(InvalidCircuitDataError):
            circuit_from_dict(data)

        data_false = {"schema_version": False, "num_qubits": 1, "operations": []}
        with pytest.raises(InvalidCircuitDataError):
            circuit_from_dict(data_false)

    def test_bool_num_qubits_is_rejected(self):
        data = {"schema_version": 1, "num_qubits": True, "operations": []}
        with pytest.raises(InvalidCircuitDataError):
            circuit_from_dict(data)

        data_false = {"schema_version": 1, "num_qubits": False, "operations": []}
        with pytest.raises(InvalidCircuitDataError):
            circuit_from_dict(data_false)

    def test_bool_target_qubit_is_rejected(self):
        data = {
            "schema_version": 1,
            "num_qubits": 1,
            "operations": [{"gate_name": "H", "targets": [True]}],
        }
        with pytest.raises(InvalidCircuitDataError):
            circuit_from_dict(data)

    def test_bool_control_qubit_is_rejected(self):
        data = {
            "schema_version": 1,
            "num_qubits": 2,
            "operations": [
                {"gate_name": "CNOT", "targets": [1], "controls": [False]}
            ],
        }
        with pytest.raises(InvalidCircuitDataError):
            circuit_from_dict(data)

    def test_controls_wrong_type_not_a_list(self):
        data = {
            "schema_version": 1,
            "num_qubits": 2,
            "operations": [
                {"gate_name": "CNOT", "targets": [1], "controls": 0}
            ],
        }
        with pytest.raises(InvalidCircuitDataError):
            circuit_from_dict(data)

    def test_controls_wrong_type_string(self):
        data = {
            "schema_version": 1,
            "num_qubits": 2,
            "operations": [
                {"gate_name": "CNOT", "targets": [1], "controls": "0"}
            ],
        }
        with pytest.raises(InvalidCircuitDataError):
            circuit_from_dict(data)

    def test_explicit_theta_none_is_valid_for_non_parameterized_gate(self):
        # theta: null in the JSON schema is the normal/expected shape for
        # every non-parameterized gate (see CircuitOperation.to_dict);
        # this must succeed, not raise.
        data = {
            "schema_version": 1,
            "num_qubits": 1,
            "operations": [{"gate_name": "H", "targets": [0], "theta": None}],
        }
        circuit = circuit_from_dict(data)
        assert circuit.operations[0].theta is None
        assert circuit.operations[0].gate_name == "H"

    def test_json_top_level_not_an_object_list(self):
        # Valid JSON, but decodes to a list rather than an object/mapping.
        with pytest.raises(InvalidCircuitDataError):
            load_circuit_json("[1, 2, 3]")

    def test_json_top_level_not_an_object_number(self):
        with pytest.raises(InvalidCircuitDataError):
            load_circuit_json("42")

    def test_json_top_level_not_an_object_string(self):
        with pytest.raises(InvalidCircuitDataError):
            load_circuit_json('"just a string"')

    def test_load_circuit_json_rejects_non_str_input(self):
        with pytest.raises(InvalidCircuitDataError):
            load_circuit_json(12345)  # type: ignore[arg-type]

        with pytest.raises(InvalidCircuitDataError):
            load_circuit_json(None)  # type: ignore[arg-type]

        with pytest.raises(InvalidCircuitDataError):
            load_circuit_json({"schema_version": 1})  # type: ignore[arg-type]

    def test_circuit_from_dict_rejects_non_mapping_types(self):
        for bad_value in (["a", "list"], 5, "a string", None, 3.14):
            with pytest.raises(InvalidCircuitDataError):
                circuit_from_dict(bad_value)  # type: ignore[arg-type]

    def test_save_to_nonexistent_directory_raises_save_load_error(self, tmp_path):
        circuit = _bell_circuit()
        bad_path = tmp_path / "no_such_subdir" / "circuit.json"
        with pytest.raises(SaveLoadError):
            save_circuit(circuit, bad_path)

    def test_save_to_nonexistent_directory_does_not_raise_invalid_circuit_data_error(
        self, tmp_path
    ):
        # A missing directory is an I/O problem, not a malformed-circuit
        # problem -- it should surface as the base SaveLoadError, not be
        # mistaken for InvalidCircuitDataError.
        circuit = _bell_circuit()
        bad_path = tmp_path / "missing" / "circuit.json"
        with pytest.raises(SaveLoadError) as exc_info:
            save_circuit(circuit, bad_path)
        assert not isinstance(exc_info.value, InvalidCircuitDataError)


# ==========================================================================
# Immutability
# ==========================================================================
class TestImmutability:
    def test_save_does_not_modify_source_circuit(self):
        original = _multi_gate_circuit()
        before = original.to_dict()

        _ = circuit_to_dict(original)

        after = original.to_dict()
        assert before == after

    def test_save_circuit_json_does_not_modify_source_circuit(self):
        original = _bell_circuit()
        before = original.to_dict()
        save_circuit_json(original)
        assert original.to_dict() == before

    def test_loaded_circuit_is_independent_object(self):
        original = _bell_circuit()
        saved = circuit_to_dict(original)
        loaded = circuit_from_dict(saved)

        assert loaded is not original
        assert loaded.to_dict() == original.to_dict()

        # Mutating the loaded circuit must not affect the original.
        loaded.h(1)
        assert loaded.to_dict() != original.to_dict()

    def test_save_to_file_does_not_modify_source_circuit(self, tmp_path):
        original = _multi_gate_circuit()
        before = original.to_dict()
        save_circuit(original, tmp_path / "out.json")
        assert original.to_dict() == before


# ==========================================================================
# Security
# ==========================================================================
class TestSecurity:
    def test_module_does_not_use_eval_exec_or_pickle(self):
        import inspect
        import simulator.save_load as save_load_module

        source = inspect.getsource(save_load_module)
        assert "eval(" not in source
        assert "exec(" not in source
        assert "import pickle" not in source
        assert "pickle." not in source

    def test_loading_never_executes_the_circuit(self, tmp_path, monkeypatch):
        original = _bell_circuit()
        path = tmp_path / "circuit.json"
        save_circuit(original, path)

        # If load_circuit ever executed the circuit it would need
        # StateVector/GateEngine machinery; simply confirm the loaded
        # object is a bare, unexecuted Circuit with no run-state.
        loaded = load_circuit(path)
        assert isinstance(loaded, Circuit)
        assert loaded.gate_count == original.gate_count

    def test_malicious_looking_gate_name_is_rejected_not_executed(self):
        data = {
            "schema_version": 1,
            "num_qubits": 1,
            "operations": [
                {"gate_name": "__import__('os').system('echo pwned')", "targets": [0]}
            ],
        }
        with pytest.raises(InvalidCircuitDataError):
            circuit_from_dict(data)


# ==========================================================================
# JSON safety
# ==========================================================================
class TestJsonSafety:
    def test_circuit_to_dict_is_json_dumpable_without_custom_encoder(self):
        circuit = _multi_gate_circuit()
        payload = circuit_to_dict(circuit)
        # Must not raise TypeError for non-serializable objects.
        text = json.dumps(payload)
        assert isinstance(text, str)

    def test_circuit_to_dict_contains_no_tuples(self):
        circuit = _multi_gate_circuit()
        payload = circuit_to_dict(circuit)
        for operation in payload["operations"]:
            assert isinstance(operation["targets"], list)
            assert isinstance(operation["controls"], list)

    def test_numpy_scalar_target_qubit_is_converted_to_plain_int(self):
        # Pass an *actual* NumPy scalar straight through (no int() cast at
        # the call site) -- this is what happens if a caller builds a
        # circuit from array-derived indices (e.g. np.argsort results).
        np = pytest.importorskip("numpy")
        circuit = Circuit(1)
        circuit.h(np.int64(0))
        assert isinstance(circuit.operations[0].targets[0], np.integer)

        payload = circuit_to_dict(circuit)
        text = json.dumps(payload)  # must not raise TypeError
        assert isinstance(text, str)

        target_value = payload["operations"][0]["targets"][0]
        assert type(target_value) is int
        assert target_value == 0

    def test_numpy_scalar_control_and_target_qubits_are_converted(self):
        np = pytest.importorskip("numpy")
        circuit = Circuit(2)
        circuit.cnot(np.int32(0), np.int32(1))
        assert isinstance(circuit.operations[0].controls[0], np.integer)
        assert isinstance(circuit.operations[0].targets[0], np.integer)

        payload = circuit_to_dict(circuit)
        json.dumps(payload)  # must not raise

        operation = payload["operations"][0]
        for value in operation["targets"] + operation["controls"]:
            assert type(value) is int

    def test_numpy_scalar_theta_is_converted_to_plain_float(self):
        np = pytest.importorskip("numpy")
        circuit = Circuit(1)
        circuit.rx(0, np.float64(1.25))
        assert isinstance(circuit.operations[0].theta, np.floating)

        payload = circuit_to_dict(circuit)
        json.dumps(payload)  # must not raise TypeError

        theta = payload["operations"][0]["theta"]
        assert type(theta) is float
        assert theta == 1.25

    def test_numpy_scalar_round_trip_through_full_save_load(self):
        np = pytest.importorskip("numpy")
        circuit = Circuit(2)
        circuit.h(np.int64(0))
        circuit.rx(np.int64(1), np.float64(0.75))
        circuit.cnot(np.int64(0), np.int64(1))

        text = save_circuit_json(circuit)
        loaded = load_circuit_json(text)

        # The loaded circuit must hold plain Python types, not NumPy
        # scalars, and must match the original circuit's operations.
        for op in loaded.operations:
            for value in (*op.targets, *op.controls):
                assert type(value) is int
            if op.theta is not None:
                assert type(op.theta) is float

        assert [op.gate_name for op in loaded.operations] == [
            op.gate_name for op in circuit.operations
        ]


# ==========================================================================
# Determinism
# ==========================================================================
class TestDeterminism:
    def test_repeated_serialization_is_identical(self):
        circuit = _multi_gate_circuit()
        first = save_circuit_json(circuit)
        second = save_circuit_json(circuit)
        assert first == second

    def test_theta_precision_is_not_rounded(self):
        circuit = Circuit(1)
        circuit.rx(0, 1.5707963267948966)
        payload = circuit_to_dict(circuit)
        assert payload["operations"][0]["theta"] == 1.5707963267948966

    def test_key_ordering_is_stable(self):
        circuit = _bell_circuit()
        text1 = save_circuit_json(circuit)
        text2 = save_circuit_json(circuit)
        assert text1 == text2
        data = json.loads(text1)
        assert list(data.keys()) == ["schema_version", "num_qubits", "operations"]
