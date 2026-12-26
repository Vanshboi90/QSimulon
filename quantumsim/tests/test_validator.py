"""test_validator.py

Pytest suite for `simulator/validator.py`.

Organized to mirror the module's own sections:
    * backward-compatible raising API (unchanged exception types/behavior)
    * validation codes attached to every raised exception
    * the new report-based `validate_circuit` API (errors, warnings, stats)
    * warning heuristics (empty circuit, unused qubits, identity ops,
      negligible rotations, redundant consecutive gates)
    * extensibility (`register_gate_arity`)
    * pure utility functions

Run with:
    pytest test_validator.py -v
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from simulator import validator as v


# ==========================================================================
# Fixtures / helpers
# ==========================================================================
def _identity_matrix(n: int = 1) -> np.ndarray:
    return np.eye(2 ** n, dtype=complex)


def _hadamard_matrix() -> np.ndarray:
    return (1 / math.sqrt(2)) * np.array([[1, 1], [1, -1]], dtype=complex)


def _non_unitary_matrix() -> np.ndarray:
    return np.array([[1, 1], [0, 1]], dtype=complex)


# ==========================================================================
# validate_num_qubits
# ==========================================================================
class TestValidateNumQubits:
    @pytest.mark.parametrize("n", [1, 2, 3, 4])
    def test_accepts_in_range(self, n):
        v.validate_num_qubits(n)  # should not raise

    @pytest.mark.parametrize("n", [0, -1, 5, 100])
    def test_rejects_out_of_range(self, n):
        with pytest.raises(ValueError) as exc_info:
            v.validate_num_qubits(n)
        assert exc_info.value.code == v.ValidationCode.INVALID_NUM_QUBITS_RANGE

    @pytest.mark.parametrize("n", ["2", 2.0, None, [2], True, False])
    def test_rejects_wrong_type(self, n):
        with pytest.raises(TypeError) as exc_info:
            v.validate_num_qubits(n)
        assert exc_info.value.code == v.ValidationCode.INVALID_NUM_QUBITS_TYPE

    def test_bool_rejected_even_though_bool_is_int_subclass(self):
        with pytest.raises(TypeError):
            v.validate_num_qubits(True)


# ==========================================================================
# validate_qubit_index / validate_qubit_indices
# ==========================================================================
class TestValidateQubitIndex:
    def test_valid_index(self):
        v.validate_qubit_index(0, 4)
        v.validate_qubit_index(3, 4)

    def test_negative_index_rejected(self):
        with pytest.raises(ValueError) as exc_info:
            v.validate_qubit_index(-1, 4)
        assert exc_info.value.code == v.ValidationCode.INVALID_QUBIT_INDEX_RANGE

    def test_index_equal_to_total_rejected(self):
        with pytest.raises(ValueError):
            v.validate_qubit_index(4, 4)

    def test_non_int_index_rejected(self):
        with pytest.raises(TypeError) as exc_info:
            v.validate_qubit_index(1.5, 4)
        assert exc_info.value.code == v.ValidationCode.INVALID_QUBIT_INDEX_TYPE

    def test_non_int_total_qubits_rejected(self):
        with pytest.raises(TypeError):
            v.validate_qubit_index(0, "4")

    def test_non_positive_total_qubits_rejected(self):
        with pytest.raises(ValueError):
            v.validate_qubit_index(0, 0)

    def test_op_index_appears_in_message(self):
        with pytest.raises(ValueError) as exc_info:
            v.validate_qubit_index(9, 2, op_index=3)
        assert "Operation #3" in str(exc_info.value)


class TestValidateQubitIndices:
    def test_valid_indices(self):
        v.validate_qubit_indices([0, 1, 2], 4)

    def test_empty_indices_rejected(self):
        with pytest.raises(ValueError) as exc_info:
            v.validate_qubit_indices([], 4)
        assert exc_info.value.code == v.ValidationCode.EMPTY_TARGETS

    def test_duplicate_indices_rejected(self):
        with pytest.raises(ValueError) as exc_info:
            v.validate_qubit_indices([0, 1, 0], 4)
        assert exc_info.value.code == v.ValidationCode.DUPLICATE_QUBIT_INDEX

    def test_out_of_range_index_rejected(self):
        with pytest.raises(ValueError):
            v.validate_qubit_indices([0, 9], 4)

    @pytest.mark.parametrize("bad", ["abc", b"abc", 123, None])
    def test_non_sequence_rejected(self, bad):
        with pytest.raises(TypeError):
            v.validate_qubit_indices(bad, 4)


# ==========================================================================
# validate_controls_targets
# ==========================================================================
class TestValidateControlsTargets:
    def test_valid_disjoint_controls_and_targets(self):
        v.validate_controls_targets([0], [1], 4)
        v.validate_controls_targets([], [0, 1], 4)  # SWAP-like: no controls

    def test_empty_targets_rejected(self):
        with pytest.raises(ValueError) as exc_info:
            v.validate_controls_targets([0], [], 4)
        assert exc_info.value.code == v.ValidationCode.EMPTY_TARGETS

    def test_duplicate_control_rejected(self):
        with pytest.raises(ValueError) as exc_info:
            v.validate_controls_targets([0, 0], [1], 4)
        assert exc_info.value.code == v.ValidationCode.DUPLICATE_CONTROL

    def test_duplicate_target_rejected(self):
        with pytest.raises(ValueError) as exc_info:
            v.validate_controls_targets([0], [1, 1], 4)
        assert exc_info.value.code == v.ValidationCode.DUPLICATE_TARGET

    def test_control_target_overlap_rejected(self):
        with pytest.raises(v.ValidationError) as exc_info:
            v.validate_controls_targets([0], [0], 4)
        assert exc_info.value.code == v.ValidationCode.CONTROL_TARGET_OVERLAP

    def test_multi_qubit_overlap_reports_all_offenders(self):
        with pytest.raises(v.ValidationError) as exc_info:
            v.validate_controls_targets([0, 1], [1, 2], 4)
        assert "1" in str(exc_info.value)

    def test_out_of_range_control_rejected(self):
        with pytest.raises(ValueError):
            v.validate_controls_targets([9], [0], 4)

    def test_gate_label_appears_in_message_when_provided(self):
        with pytest.raises(v.ValidationError) as exc_info:
            v.validate_controls_targets([0], [0], 4, gate="CNOT")
        assert "CNOT" in str(exc_info.value)

    @pytest.mark.parametrize("bad", ["ab", b"ab", 5])
    def test_non_sequence_controls_rejected(self, bad):
        with pytest.raises(TypeError):
            v.validate_controls_targets(bad, [0], 4)

    @pytest.mark.parametrize("bad", ["ab", b"ab", 5])
    def test_non_sequence_targets_rejected(self, bad):
        with pytest.raises(TypeError):
            v.validate_controls_targets([0], bad, 4)


# ==========================================================================
# validate_gate_qubits
# ==========================================================================
class TestValidateGateQubits:
    @pytest.mark.parametrize(
        "gate,targets,controls",
        [
            ("H", [0], None),
            ("x", [0], []),
            ("Hadamard", [0], None),
            ("cnot", [1], [0]),
            ("CX", [1], [0]),
            ("SWAP", [0, 1], None),
            ("Toffoli", [2], [0, 1]),
            ("CSWAP", [1, 2], [0]),
            ("RX", [0], None),
            ("P", [0], None),
        ],
    )
    def test_valid_arity_combinations(self, gate, targets, controls):
        v.validate_gate_qubits(gate, targets, controls)

    def test_wrong_control_count_rejected(self):
        with pytest.raises(v.ValidationError) as exc_info:
            v.validate_gate_qubits("CNOT", [1], [0, 2])
        assert exc_info.value.code == v.ValidationCode.INVALID_GATE_ARITY

    def test_wrong_target_count_rejected(self):
        with pytest.raises(v.ValidationError) as exc_info:
            v.validate_gate_qubits("H", [0, 1])
        assert exc_info.value.code == v.ValidationCode.INVALID_GATE_ARITY

    def test_unknown_gate_rejected(self):
        with pytest.raises(v.ValidationError) as exc_info:
            v.validate_gate_qubits("NOT_A_GATE", [0])
        assert exc_info.value.code == v.ValidationCode.UNKNOWN_GATE

    def test_gate_object_with_symbol_attribute(self):
        class FakeGate:
            symbol = "H"
            name = "Hadamard"

        v.validate_gate_qubits(FakeGate(), [0])

    def test_gate_object_without_symbol_or_name_rejected(self):
        class FakeGate:
            pass

        with pytest.raises(TypeError):
            v.validate_gate_qubits(FakeGate(), [0])

    def test_dagger_symbol_normalized(self):
        class FakeGate:
            symbol = "S\u2020"

        v.validate_gate_qubits(FakeGate(), [0])  # SDG: 0 controls, 1 target


# ==========================================================================
# validate_theta
# ==========================================================================
class TestValidateTheta:
    @pytest.mark.parametrize("theta", [0, 0.0, math.pi, -math.pi, 3.14159, 10**6])
    def test_valid_theta(self, theta):
        v.validate_theta(theta)

    def test_nan_rejected(self):
        with pytest.raises(ValueError) as exc_info:
            v.validate_theta(float("nan"))
        assert exc_info.value.code == v.ValidationCode.INVALID_THETA_VALUE

    def test_infinity_rejected(self):
        with pytest.raises(ValueError):
            v.validate_theta(float("inf"))
        with pytest.raises(ValueError):
            v.validate_theta(float("-inf"))

    @pytest.mark.parametrize("theta", [True, False, None, "1.0", [1.0], 1 + 2j])
    def test_wrong_type_rejected(self, theta):
        with pytest.raises(TypeError) as exc_info:
            v.validate_theta(theta)
        assert exc_info.value.code == v.ValidationCode.INVALID_THETA_TYPE

    def test_numpy_integer_scalar_rejected(self):
        # np.int64 (unlike np.float64, which subclasses Python's float)
        # is neither an int nor a float subclass, so it is rejected.
        with pytest.raises(TypeError):
            v.validate_theta(np.int64(1))

    def test_numpy_float64_accepted(self):
        # np.float64 subclasses Python's built-in float on CPython, so
        # it satisfies validate_theta's isinstance(theta, (int, float))
        # check -- this mirrors the original module's behavior.
        v.validate_theta(np.float64(1.0))


# ==========================================================================
# validate_matrix
# ==========================================================================
class TestValidateMatrix:
    def test_valid_unitary_matrix(self):
        v.validate_matrix(_hadamard_matrix(), 1)
        v.validate_matrix(_identity_matrix(2), 2)

    def test_non_ndarray_rejected(self):
        with pytest.raises(TypeError) as exc_info:
            v.validate_matrix([[1, 0], [0, 1]], 1)
        assert exc_info.value.code == v.ValidationCode.INVALID_MATRIX_TYPE

    def test_non_square_rejected(self):
        with pytest.raises(v.ValidationError) as exc_info:
            v.validate_matrix(np.zeros((2, 3)), 1)
        assert exc_info.value.code == v.ValidationCode.INVALID_MATRIX_SHAPE

    def test_wrong_dimension_for_num_qubits_rejected(self):
        with pytest.raises(v.ValidationError) as exc_info:
            v.validate_matrix(_identity_matrix(1), 2)
        assert exc_info.value.code == v.ValidationCode.INVALID_MATRIX_SHAPE

    def test_non_unitary_rejected(self):
        with pytest.raises(v.ValidationError) as exc_info:
            v.validate_matrix(_non_unitary_matrix(), 1)
        assert exc_info.value.code == v.ValidationCode.MATRIX_NOT_UNITARY

    def test_invalid_num_qubits_type_rejected(self):
        with pytest.raises(TypeError):
            v.validate_matrix(_identity_matrix(1), "1")

    def test_non_positive_num_qubits_rejected(self):
        with pytest.raises(ValueError):
            v.validate_matrix(_identity_matrix(1), 0)


# ==========================================================================
# validate_circuit_size
# ==========================================================================
class TestValidateCircuitSize:
    def test_valid_size(self):
        v.validate_circuit_size(10, 100)
        v.validate_circuit_size(0, 100)

    def test_exceeds_max_rejected(self):
        with pytest.raises(ValueError):
            v.validate_circuit_size(101, 100)

    def test_negative_rejected(self):
        with pytest.raises(ValueError):
            v.validate_circuit_size(-1, 100)

    @pytest.mark.parametrize("bad", ["10", 1.5, None])
    def test_wrong_type_rejected(self, bad):
        with pytest.raises(TypeError):
            v.validate_circuit_size(bad, 100)

    def test_default_max_operations_used(self):
        v.validate_circuit_size(v.DEFAULT_MAX_CIRCUIT_OPERATIONS)
        with pytest.raises(ValueError):
            v.validate_circuit_size(v.DEFAULT_MAX_CIRCUIT_OPERATIONS + 1)


# ==========================================================================
# Utility functions
# ==========================================================================
class TestUtilityFunctions:
    def test_is_valid_qubit_index_true(self):
        assert v.is_valid_qubit_index(2, 4) is True

    def test_is_valid_qubit_index_false_for_out_of_range(self):
        assert v.is_valid_qubit_index(9, 4) is False

    def test_is_valid_qubit_index_false_for_bad_type(self):
        assert v.is_valid_qubit_index("2", 4) is False

    def test_is_unitary_true_for_hadamard(self):
        assert v.is_unitary(_hadamard_matrix()) is True

    def test_is_unitary_false_for_non_unitary(self):
        assert v.is_unitary(_non_unitary_matrix()) is False

    def test_is_unitary_false_for_non_square(self):
        assert v.is_unitary(np.zeros((2, 3))) is False

    def test_expected_dimension(self):
        assert v.expected_dimension(1) == 2
        assert v.expected_dimension(4) == 16

    def test_expected_dimension_rejects_bad_input(self):
        with pytest.raises(TypeError):
            v.expected_dimension("2")
        with pytest.raises(ValueError):
            v.expected_dimension(0)


# ==========================================================================
# register_gate_arity (extensibility)
# ==========================================================================
class TestRegisterGateArity:
    def test_register_and_use_custom_gate(self):
        v.register_gate_arity("MYCUSTOMGATE", 1, 1)
        v.validate_gate_qubits("MyCustomGate", [1], [0])  # case-insensitive lookup

    def test_register_overrides_existing_entry(self):
        v.register_gate_arity("TESTGATE_A", 0, 1)
        v.validate_gate_qubits("TESTGATE_A", [0])
        v.register_gate_arity("TESTGATE_A", 1, 1)
        with pytest.raises(v.ValidationError):
            v.validate_gate_qubits("TESTGATE_A", [0])  # now needs a control
        v.validate_gate_qubits("TESTGATE_A", [1], [0])

    def test_rejects_zero_zero_arity(self):
        with pytest.raises(ValueError):
            v.register_gate_arity("USELESSGATE", 0, 0)

    def test_rejects_negative_counts(self):
        with pytest.raises(ValueError):
            v.register_gate_arity("BADGATE", -1, 1)

    def test_rejects_non_string_name(self):
        with pytest.raises(TypeError):
            v.register_gate_arity(123, 0, 1)

    def test_rejects_non_int_counts(self):
        with pytest.raises(TypeError):
            v.register_gate_arity("BADGATE2", "1", 1)


# ==========================================================================
# ValidationIssue / ValidationReport data model
# ==========================================================================
class TestValidationIssue:
    def test_str_includes_code_and_message(self):
        issue = v.ValidationIssue(
            code=v.ValidationCode.UNKNOWN_GATE,
            severity=v.Severity.ERROR,
            message="unknown gate 'FOO'",
        )
        text = str(issue)
        assert "VAL010" in text
        assert "unknown gate 'FOO'" in text

    def test_str_includes_operation_gate_and_qubits(self):
        issue = v.ValidationIssue(
            code=v.ValidationCode.CONTROL_TARGET_OVERLAP,
            severity=v.Severity.ERROR,
            message="overlap",
            operation_index=2,
            gate="CNOT",
            qubits=(0, 0),
            recommendation="fix it",
        )
        text = str(issue)
        assert "[op #2]" in text
        assert "gate=CNOT" in text
        assert "qubits=[0, 0]" in text
        assert "fix it" in text


class TestValidationReport:
    def test_empty_report_is_valid(self):
        report = v.ValidationReport()
        assert report.is_valid is True
        assert bool(report) is True
        assert report.has_warnings is False

    def test_report_with_errors_is_invalid(self):
        report = v.ValidationReport()
        report.errors.append(
            v.ValidationIssue(
                code=v.ValidationCode.UNKNOWN_GATE,
                severity=v.Severity.ERROR,
                message="boom",
            )
        )
        assert report.is_valid is False
        assert bool(report) is False

    def test_raise_if_invalid_raises_validation_error(self):
        report = v.ValidationReport()
        report.errors.append(
            v.ValidationIssue(
                code=v.ValidationCode.UNKNOWN_GATE,
                severity=v.Severity.ERROR,
                message="boom",
            )
        )
        with pytest.raises(v.ValidationError) as exc_info:
            report.raise_if_invalid()
        assert exc_info.value.code == v.ValidationCode.UNKNOWN_GATE

    def test_raise_if_invalid_noop_when_valid(self):
        report = v.ValidationReport()
        report.raise_if_invalid()  # should not raise

    def test_summary_format(self):
        report = v.ValidationReport(statistics={"num_operations": 5})
        assert "0 error(s)" in report.summary()
        assert "5 operation(s)" in report.summary()


# ==========================================================================
# validate_circuit (report API) -- errors
# ==========================================================================
class TestValidateCircuitErrors:
    def test_valid_circuit_has_no_errors(self):
        ops = [("H", [0]), ("CNOT", [1], [0])]
        report = v.validate_circuit(ops, num_qubits=2)
        assert report.is_valid
        assert report.errors == []

    def test_invalid_num_qubits_short_circuits_cleanly(self):
        report = v.validate_circuit([], num_qubits=0)
        assert not report.is_valid
        assert report.errors[0].code == v.ValidationCode.INVALID_NUM_QUBITS_RANGE

    def test_unknown_gate_reported_with_operation_index(self):
        ops = [("H", [0]), ("NOPE", [1])]
        report = v.validate_circuit(ops, num_qubits=2)
        assert not report.is_valid
        assert any(
            e.code == v.ValidationCode.UNKNOWN_GATE and e.operation_index == 1
            for e in report.errors
        )

    def test_out_of_range_qubit_reported(self):
        ops = [("H", [5])]
        report = v.validate_circuit(ops, num_qubits=2)
        assert not report.is_valid
        assert any(
            e.code == v.ValidationCode.INVALID_QUBIT_INDEX_RANGE for e in report.errors
        )

    def test_control_target_overlap_reported(self):
        ops = [("CNOT", [0], [0])]
        report = v.validate_circuit(ops, num_qubits=2)
        assert not report.is_valid
        assert any(
            e.code == v.ValidationCode.CONTROL_TARGET_OVERLAP for e in report.errors
        )

    def test_wrong_arity_reported(self):
        ops = [("SWAP", [0])]
        report = v.validate_circuit(ops, num_qubits=2)
        assert not report.is_valid
        assert any(e.code == v.ValidationCode.INVALID_GATE_ARITY for e in report.errors)

    def test_invalid_theta_reported(self):
        ops = [("RX", [0], [], float("nan"))]
        report = v.validate_circuit(ops, num_qubits=1)
        assert not report.is_valid
        assert any(e.code == v.ValidationCode.INVALID_THETA_VALUE for e in report.errors)

    def test_multiple_bad_operations_all_reported_in_one_pass(self):
        ops = [
            ("NOPE1", [0]),
            ("NOPE2", [1]),
            ("CNOT", [9], [9]),
        ]
        report = v.validate_circuit(ops, num_qubits=2)
        # Both unknown gates plus the overlap/out-of-range issues on op 2.
        assert len(report.errors) >= 3

    def test_malformed_operation_reported_without_crashing(self):
        ops = [("H", [0]), 12345]
        report = v.validate_circuit(ops, num_qubits=1)
        assert not report.is_valid
        assert any(
            e.code == v.ValidationCode.MALFORMED_OPERATION and e.operation_index == 1
            for e in report.errors
        )

    def test_dict_shaped_operation_supported(self):
        ops = [{"gate": "H", "targets": [0]}, {"gate": "CNOT", "targets": [1], "controls": [0]}]
        report = v.validate_circuit(ops, num_qubits=2)
        assert report.is_valid

    def test_object_shaped_operation_supported(self):
        class Op:
            def __init__(self, gate, targets, controls=None, theta=None):
                self.gate = gate
                self.targets = targets
                self.controls = controls
                self.theta = theta

        ops = [Op("H", [0]), Op("RX", [1], theta=0.5)]
        report = v.validate_circuit(ops, num_qubits=2)
        assert report.is_valid

    def test_raise_on_error_true_raises_after_full_pass(self):
        ops = [("NOPE", [0])]
        with pytest.raises(v.ValidationError):
            v.validate_circuit(ops, num_qubits=1, raise_on_error=True)

    def test_raise_on_error_false_by_default(self):
        ops = [("NOPE", [0])]
        report = v.validate_circuit(ops, num_qubits=1)  # should not raise
        assert not report.is_valid

    def test_circuit_size_limit_enforced(self):
        ops = [("H", [0])] * 5
        report = v.validate_circuit(ops, num_qubits=1, max_operations=3)
        assert any(e.code == v.ValidationCode.CIRCUIT_TOO_LARGE for e in report.errors)


# ==========================================================================
# validate_circuit (report API) -- warnings
# ==========================================================================
class TestValidateCircuitWarnings:
    def test_empty_circuit_warns(self):
        report = v.validate_circuit([], num_qubits=2)
        assert report.is_valid
        assert any(w.code == v.ValidationCode.EMPTY_CIRCUIT for w in report.warnings)

    def test_unused_qubit_warns(self):
        ops = [("H", [0])]
        report = v.validate_circuit(ops, num_qubits=3)
        unused_warning = next(
            w for w in report.warnings if w.code == v.ValidationCode.UNUSED_QUBIT
        )
        assert 1 in unused_warning.qubits
        assert 2 in unused_warning.qubits
        assert 0 not in unused_warning.qubits

    def test_no_unused_qubit_warning_when_all_used(self):
        ops = [("H", [0]), ("X", [1])]
        report = v.validate_circuit(ops, num_qubits=2)
        assert not any(w.code == v.ValidationCode.UNUSED_QUBIT for w in report.warnings)

    def test_identity_gate_warns(self):
        ops = [("I", [0])]
        report = v.validate_circuit(ops, num_qubits=1)
        assert any(w.code == v.ValidationCode.IDENTITY_OPERATION for w in report.warnings)

    def test_negligible_rotation_warns(self):
        ops = [("RZ", [0], [], 1e-12)]
        report = v.validate_circuit(ops, num_qubits=1)
        assert any(w.code == v.ValidationCode.NEGLIGIBLE_ROTATION for w in report.warnings)

    def test_negligible_rotation_at_two_pi_warns(self):
        ops = [("RX", [0], [], 2 * math.pi)]
        report = v.validate_circuit(ops, num_qubits=1)
        assert any(w.code == v.ValidationCode.NEGLIGIBLE_ROTATION for w in report.warnings)

    def test_non_negligible_rotation_does_not_warn(self):
        ops = [("RX", [0], [], math.pi / 2)]
        report = v.validate_circuit(ops, num_qubits=1)
        assert not any(
            w.code == v.ValidationCode.NEGLIGIBLE_ROTATION for w in report.warnings
        )

    def test_duplicate_consecutive_self_inverse_gate_warns(self):
        ops = [("H", [0]), ("H", [0])]
        report = v.validate_circuit(ops, num_qubits=1)
        assert any(
            w.code == v.ValidationCode.DUPLICATE_CONSECUTIVE_GATE for w in report.warnings
        )

    def test_non_consecutive_repeat_does_not_warn(self):
        ops = [("H", [0]), ("X", [0]), ("H", [0])]
        report = v.validate_circuit(ops, num_qubits=1)
        assert not any(
            w.code == v.ValidationCode.DUPLICATE_CONSECUTIVE_GATE for w in report.warnings
        )

    def test_consecutive_different_qubits_does_not_warn(self):
        ops = [("H", [0]), ("H", [1])]
        report = v.validate_circuit(ops, num_qubits=2)
        assert not any(
            w.code == v.ValidationCode.DUPLICATE_CONSECUTIVE_GATE for w in report.warnings
        )

    def test_collect_warnings_false_skips_all_warnings(self):
        ops = []
        report = v.validate_circuit([], num_qubits=2, collect_warnings=False)
        assert report.warnings == []
        ops2 = [("I", [0])]
        report2 = v.validate_circuit(ops2, num_qubits=1, collect_warnings=False)
        assert report2.warnings == []

    def test_warnings_never_make_report_invalid(self):
        ops = [("I", [0]), ("RZ", [0], [], 0.0)]
        report = v.validate_circuit(ops, num_qubits=2)  # qubit 1 also unused
        assert report.is_valid
        assert len(report.warnings) >= 2


# ==========================================================================
# validate_circuit -- statistics
# ==========================================================================
class TestValidateCircuitStatistics:
    def test_statistics_keys_present(self):
        ops = [("H", [0]), ("CNOT", [1], [0])]
        report = v.validate_circuit(ops, num_qubits=2)
        for key in (
            "num_operations", "num_qubits", "gate_counts",
            "qubit_usage", "num_errors", "num_warnings",
        ):
            assert key in report.statistics

    def test_gate_counts_correct(self):
        ops = [("H", [0]), ("H", [1]), ("X", [0])]
        report = v.validate_circuit(ops, num_qubits=2)
        assert report.statistics["gate_counts"]["H"] == 2
        assert report.statistics["gate_counts"]["X"] == 1

    def test_qubit_usage_correct(self):
        ops = [("H", [0]), ("CNOT", [1], [0])]
        report = v.validate_circuit(ops, num_qubits=2)
        assert report.statistics["qubit_usage"] == [2, 1]

    def test_num_operations_matches_input_length(self):
        ops = [("H", [0])] * 7
        report = v.validate_circuit(ops, num_qubits=1, max_operations=100)
        assert report.statistics["num_operations"] == 7


# ==========================================================================
# Integration: full "bad circuit" scenario
# ==========================================================================
def test_full_bad_circuit_scenario_reports_everything_at_once():
    """A single circuit with several independent problems should surface
    all of them in one pass, per the module's core design goal."""
    ops = [
        ("H", [0]),                      # fine
        ("H", [0]),                      # -> duplicate-consecutive warning
        ("CNOT", [0], [0]),               # -> control/target overlap error
        ("RZ", [1], [], 1e-15),           # -> negligible rotation warning
        ("BOGUS", [1]),                   # -> unknown gate error
        ("I", [1]),                       # -> identity warning
    ]
    report = v.validate_circuit(ops, num_qubits=3)  # qubit 2 unused too

    assert not report.is_valid
    error_codes = {e.code for e in report.errors}
    warning_codes = {w.code for w in report.warnings}

    assert v.ValidationCode.CONTROL_TARGET_OVERLAP in error_codes
    assert v.ValidationCode.UNKNOWN_GATE in error_codes
    assert v.ValidationCode.DUPLICATE_CONSECUTIVE_GATE in warning_codes
    assert v.ValidationCode.NEGLIGIBLE_ROTATION in warning_codes
    assert v.ValidationCode.IDENTITY_OPERATION in warning_codes
    assert v.ValidationCode.UNUSED_QUBIT in warning_codes


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
