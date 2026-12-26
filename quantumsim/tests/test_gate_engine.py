"""test_gate_engine.py

Test suite for :mod:`simulator.gate_engine`.

Organized into two halves:

    * **Backward-compatibility tests** -- verify every pre-existing
      public method (`apply_gate`, `apply_single_qubit_gate`,
      `apply_two_qubit_gate`, `apply_three_qubit_gate`, `expand_gate`,
      `validate_targets`, `tensor_product`) and every pre-existing
      exception type still behave exactly as before the refactor.
    * **New-feature tests** -- cover `apply_operations` (batch
      execution over `CircuitOperation`/mapping/tuple shapes),
      `ExecutionStats`/`last_stats`, `OperationExecutionError` context
      and exception chaining, the generic N-qubit dispatch fallback,
      and the `verbose` logging trace.

Run with::

    pytest test_gate_engine.py -v
"""
from __future__ import annotations

import logging
import math

import numpy as np
import pytest

from simulator.circuit import Circuit
from simulator.gates import Gate, get_gate
from simulator.gate_engine import (
    DuplicateTargetQubitError,
    ExecutionStats,
    GateEngine,
    GateEngineError,
    GateExpansionError,
    InvalidQubitIndexError,
    OperationExecutionError,
    QubitCountMismatchError,
    UnsupportedGateArityError,
)
from simulator.statevector import StateVector

# ==========================================================================
# Shared fixtures
# ==========================================================================
SQRT2_INV = 1.0 / math.sqrt(2)


@pytest.fixture
def engine() -> GateEngine:
    """A default `GateEngine` (max_qubits=4, verbose=False)."""
    return GateEngine()


def bell_amplitudes() -> np.ndarray:
    """Expected amplitudes of |00> + |11> (normalized) in index order."""
    return np.array([SQRT2_INV, 0.0, 0.0, SQRT2_INV], dtype=complex)


# ==========================================================================
# Backward compatibility: construction
# ==========================================================================
class TestConstruction:
    def test_default_max_qubits(self) -> None:
        engine = GateEngine()
        assert engine.max_qubits == 4

    def test_custom_max_qubits(self) -> None:
        engine = GateEngine(max_qubits=2)
        assert engine.max_qubits == 2

    @pytest.mark.parametrize("bad_value", [0, -1, 2.5, "4", None])
    def test_rejects_invalid_max_qubits(self, bad_value) -> None:
        with pytest.raises(ValueError):
            GateEngine(max_qubits=bad_value)

    def test_verbose_defaults_to_false(self, engine: GateEngine) -> None:
        assert engine.verbose is False

    def test_verbose_can_be_enabled(self) -> None:
        engine = GateEngine(verbose=True)
        assert engine.verbose is True

    def test_last_stats_starts_none(self, engine: GateEngine) -> None:
        assert engine.last_stats is None


# ==========================================================================
# Backward compatibility: apply_gate dispatch + arity-specific methods
# ==========================================================================
class TestApplyGateBackwardCompatibility:
    def test_single_qubit_gate_by_name(self, engine: GateEngine) -> None:
        state = StateVector(1)
        engine.apply_gate(state, "H", targets=[0])
        expected = np.array([SQRT2_INV, SQRT2_INV], dtype=complex)
        assert np.allclose(state.amplitudes, expected)

    def test_single_qubit_gate_by_gate_instance(self, engine: GateEngine) -> None:
        state = StateVector(1)
        engine.apply_gate(state, get_gate("H"), targets=[0])
        expected = np.array([SQRT2_INV, SQRT2_INV], dtype=complex)
        assert np.allclose(state.amplitudes, expected)

    def test_parameterized_gate_requires_theta_forwarding(
        self, engine: GateEngine
    ) -> None:
        state = StateVector(1)
        engine.apply_gate(state, "RX", targets=[0], theta=math.pi)
        # RX(pi) on |0> -> -i|1> (up to global phase); check probabilities.
        assert np.allclose(state.probabilities(), [0.0, 1.0], atol=1e-8)

    def test_two_qubit_gate_produces_bell_state(self, engine: GateEngine) -> None:
        state = StateVector(2)
        engine.apply_gate(state, "H", targets=[0])
        engine.apply_gate(state, "CNOT", targets=[0, 1])
        assert np.allclose(state.amplitudes, bell_amplitudes())

    def test_three_qubit_gate_toffoli(self, engine: GateEngine) -> None:
        state = StateVector(3)
        engine.apply_gate(state, "X", targets=[0])
        engine.apply_gate(state, "X", targets=[1])
        engine.apply_gate(state, "CCX", targets=[0, 1, 2])
        # |110> -> |111>
        expected = np.zeros(8, dtype=complex)
        expected[0b111] = 1.0
        assert np.allclose(state.amplitudes, expected)

    def test_apply_gate_returns_same_state_instance(self, engine: GateEngine) -> None:
        state = StateVector(1)
        result = engine.apply_gate(state, "X", targets=[0])
        assert result is state

    def test_direct_apply_single_qubit_gate_method(self, engine: GateEngine) -> None:
        state = StateVector(2)
        engine.apply_single_qubit_gate(state, "H", [0])
        engine.apply_two_qubit_gate(state, "CNOT", [0, 1])
        assert np.allclose(state.amplitudes, bell_amplitudes())

    def test_direct_apply_three_qubit_gate_method(self, engine: GateEngine) -> None:
        state = StateVector(3)
        engine.apply_gate(state, "X", targets=[0])
        engine.apply_gate(state, "X", targets=[1])
        engine.apply_three_qubit_gate(state, "CCX", [0, 1, 2])
        expected = np.zeros(8, dtype=complex)
        expected[0b111] = 1.0
        assert np.allclose(state.amplitudes, expected)

    def test_non_adjacent_and_reordered_targets(self, engine: GateEngine) -> None:
        # CNOT with control on qubit 2, target on qubit 0 of a 3-qubit
        # register -- exercises the general basis-permutation path.
        state = StateVector(3)
        engine.apply_gate(state, "X", targets=[2])  # control qubit -> |1>
        engine.apply_gate(state, "CNOT", targets=[2, 0])
        expected = np.zeros(8, dtype=complex)
        expected[0b101] = 1.0  # q0 flipped, q2 still |1>
        assert np.allclose(state.amplitudes, expected)


class TestApplyGateBackwardCompatibleErrors:
    def test_invalid_state_type_raises_type_error(self, engine: GateEngine) -> None:
        with pytest.raises(TypeError):
            engine.apply_gate("not a statevector", "H", targets=[0])

    def test_unknown_gate_name_raises_value_error(self, engine: GateEngine) -> None:
        state = StateVector(1)
        with pytest.raises(ValueError):
            engine.apply_gate(state, "NOT_A_REAL_GATE", targets=[0])

    def test_wrong_target_count_raises_qubit_count_mismatch(
        self, engine: GateEngine
    ) -> None:
        state = StateVector(2)
        with pytest.raises(QubitCountMismatchError):
            engine.apply_gate(state, "H", targets=[0, 1])

    def test_out_of_range_target_raises_invalid_qubit_index(
        self, engine: GateEngine
    ) -> None:
        state = StateVector(2)
        with pytest.raises(InvalidQubitIndexError):
            engine.apply_gate(state, "CNOT", targets=[0, 5])

    def test_duplicate_targets_raise_duplicate_target_qubit_error(
        self, engine: GateEngine
    ) -> None:
        state = StateVector(2)
        with pytest.raises(DuplicateTargetQubitError):
            engine.apply_gate(state, "SWAP", targets=[1, 1])

    def test_negative_target_raises_invalid_qubit_index(
        self, engine: GateEngine
    ) -> None:
        state = StateVector(2)
        with pytest.raises(InvalidQubitIndexError):
            engine.apply_gate(state, "H", targets=[-1])

    def test_all_gate_engine_exceptions_are_gate_engine_error(self) -> None:
        for exc_type in (
            InvalidQubitIndexError,
            DuplicateTargetQubitError,
            QubitCountMismatchError,
            GateExpansionError,
            UnsupportedGateArityError,
            OperationExecutionError,
        ):
            assert issubclass(exc_type, GateEngineError)


# ==========================================================================
# Backward compatibility: expand_gate / validate_targets / tensor_product
# ==========================================================================
class TestExpandGate:
    def test_expand_single_qubit_gate_shape(self, engine: GateEngine) -> None:
        h = get_gate("H").matrix
        expanded = engine.expand_gate(h, [1], 3)
        assert expanded.shape == (8, 8)

    def test_expand_gate_is_unitary(self, engine: GateEngine) -> None:
        h = get_gate("H").matrix
        expanded = engine.expand_gate(h, [1], 3)
        identity = np.eye(8, dtype=complex)
        assert np.allclose(expanded @ expanded.conj().T, identity, atol=1e-8)

    def test_expand_gate_matches_manual_kron_for_middle_qubit(
        self, engine: GateEngine
    ) -> None:
        h = get_gate("H").matrix
        expanded = engine.expand_gate(h, [1], 3)
        manual = np.kron(np.eye(2), np.kron(h, np.eye(2)))
        assert np.allclose(expanded, manual, atol=1e-8)

    def test_non_square_matrix_raises_gate_expansion_error(
        self, engine: GateEngine
    ) -> None:
        with pytest.raises(GateExpansionError):
            engine.expand_gate(np.ones((2, 3)), [0], 2)

    def test_non_power_of_two_matrix_raises_gate_expansion_error(
        self, engine: GateEngine
    ) -> None:
        with pytest.raises(GateExpansionError):
            engine.expand_gate(np.eye(3), [0], 2)

    def test_arity_mismatch_raises_qubit_count_mismatch(
        self, engine: GateEngine
    ) -> None:
        h = get_gate("H").matrix
        with pytest.raises(QubitCountMismatchError):
            engine.expand_gate(h, [0, 1], 3)

    def test_register_larger_than_max_qubits_raises(self) -> None:
        engine = GateEngine(max_qubits=2)
        h = get_gate("H").matrix
        with pytest.raises(GateExpansionError):
            engine.expand_gate(h, [0], 3)


class TestValidateTargets:
    def test_valid_targets_pass_silently(self, engine: GateEngine) -> None:
        engine.validate_targets([0, 1], 3)  # should not raise

    def test_empty_targets_raise_qubit_count_mismatch(
        self, engine: GateEngine
    ) -> None:
        with pytest.raises(QubitCountMismatchError):
            engine.validate_targets([], 3)

    def test_expected_count_mismatch_raises(self, engine: GateEngine) -> None:
        with pytest.raises(QubitCountMismatchError):
            engine.validate_targets([0], 3, expected_count=2)

    def test_non_integer_index_raises_type_error(self, engine: GateEngine) -> None:
        with pytest.raises(TypeError):
            engine.validate_targets([0, "1"], 3)


class TestTensorProduct:
    def test_two_matrices(self, engine: GateEngine) -> None:
        result = engine.tensor_product(np.eye(2), np.eye(2))
        assert result.shape == (4, 4)
        assert np.allclose(result, np.eye(4))

    def test_three_or_more_matrices(self, engine: GateEngine) -> None:
        result = engine.tensor_product(np.eye(2), np.eye(2), np.eye(2))
        assert result.shape == (8, 8)


# ==========================================================================
# New feature: apply_operations (batch execution)
# ==========================================================================
class TestApplyOperationsCircuitIntegration:
    def test_executes_circuit_operations_in_order(self, engine: GateEngine) -> None:
        circuit = Circuit(2)
        circuit.h(0)
        circuit.cnot(0, 1)

        state = StateVector(2)
        result = engine.apply_operations(state, circuit.operations)

        assert result is state
        assert np.allclose(state.amplitudes, bell_amplitudes())

    def test_executes_parameterized_gates_from_circuit(
        self, engine: GateEngine
    ) -> None:
        circuit = Circuit(1)
        circuit.rx(0, math.pi)

        state = StateVector(1)
        engine.apply_operations(state, circuit.operations)
        assert np.allclose(state.probabilities(), [0.0, 1.0], atol=1e-8)

    def test_empty_operations_leaves_state_unchanged(self, engine: GateEngine) -> None:
        state = StateVector(2)
        original = state.amplitudes.copy()
        engine.apply_operations(state, [])
        assert np.allclose(state.amplitudes, original)
        assert engine.last_stats.total_gates == 0
        assert engine.last_stats.gates_executed == 0
        assert engine.last_stats.succeeded


class TestApplyOperationsShapes:
    def test_tuple_shape_gate_targets(self, engine: GateEngine) -> None:
        state = StateVector(2)
        engine.apply_operations(state, [("H", [0]), ("CNOT", [0, 1])])
        assert np.allclose(state.amplitudes, bell_amplitudes())

    def test_tuple_shape_with_controls(self, engine: GateEngine) -> None:
        # (gate, targets, controls) -- controls prepended to targets,
        # matching CNOT's [control, target] convention.
        state = StateVector(2)
        engine.apply_operations(state, [("H", [0]), ("CNOT", [1], [0])])
        assert np.allclose(state.amplitudes, bell_amplitudes())

    def test_tuple_shape_with_theta(self, engine: GateEngine) -> None:
        state = StateVector(1)
        engine.apply_operations(state, [("RX", [0], [], math.pi)])
        assert np.allclose(state.probabilities(), [0.0, 1.0], atol=1e-8)

    def test_mapping_shape(self, engine: GateEngine) -> None:
        state = StateVector(2)
        engine.apply_operations(
            state,
            [
                {"gate": "H", "targets": [0]},
                {"gate": "CNOT", "targets": [1], "controls": [0]},
            ],
        )
        assert np.allclose(state.amplitudes, bell_amplitudes())

    def test_mapping_shape_accepts_gate_name_key(self, engine: GateEngine) -> None:
        state = StateVector(1)
        engine.apply_operations(state, [{"gate_name": "X", "targets": [0]}])
        assert np.allclose(state.probabilities(), [0.0, 1.0], atol=1e-8)

    def test_circuit_operation_object_shape(self, engine: GateEngine) -> None:
        circuit = Circuit(2)
        circuit.h(0)
        circuit.cnot(0, 1)
        state = StateVector(2)
        # circuit.operations yields real CircuitOperation instances.
        engine.apply_operations(state, list(circuit.operations))
        assert np.allclose(state.amplitudes, bell_amplitudes())

    def test_malformed_mapping_raises_type_error(self, engine: GateEngine) -> None:
        state = StateVector(1)
        with pytest.raises(TypeError):
            engine.apply_operations(state, [{"targets": [0]}])  # missing 'gate'

    def test_malformed_tuple_raises_type_error(self, engine: GateEngine) -> None:
        state = StateVector(1)
        with pytest.raises(TypeError):
            engine.apply_operations(state, [("H",)])  # missing targets

    def test_unrecognized_shape_raises_type_error(self, engine: GateEngine) -> None:
        state = StateVector(1)
        with pytest.raises(TypeError):
            engine.apply_operations(state, [12345])


class TestApplyOperationsErrorHandling:
    def test_stop_on_error_raises_operation_execution_error(
        self, engine: GateEngine
    ) -> None:
        state = StateVector(2)
        with pytest.raises(OperationExecutionError) as excinfo:
            engine.apply_operations(state, [("H", [0]), ("CNOT", [0, 5])])

        error = excinfo.value
        assert error.gate_name == "CNOT"
        assert error.qubits == (0, 5)
        assert error.operation_index == 1
        assert isinstance(error.original_exception, InvalidQubitIndexError)

    def test_original_exception_is_chained_via_cause(
        self, engine: GateEngine
    ) -> None:
        state = StateVector(2)
        with pytest.raises(OperationExecutionError) as excinfo:
            engine.apply_operations(state, [("CNOT", [0, 5])])
        assert excinfo.value.__cause__ is excinfo.value.original_exception

    def test_state_mutated_by_successful_ops_before_failure(
        self, engine: GateEngine
    ) -> None:
        state = StateVector(2)
        with pytest.raises(OperationExecutionError):
            engine.apply_operations(state, [("X", [0]), ("CNOT", [0, 5])])
        # The X gate before the failing CNOT should still have applied.
        assert np.isclose(state.probabilities()[0b10], 1.0)

    def test_stats_reflect_partial_success_on_stop_on_error(
        self, engine: GateEngine
    ) -> None:
        state = StateVector(2)
        with pytest.raises(OperationExecutionError):
            engine.apply_operations(state, [("H", [0]), ("CNOT", [0, 5])])
        stats = engine.last_stats
        assert stats.total_gates == 2
        assert stats.gates_executed == 1
        assert stats.failed_operation_index == 1
        assert not stats.succeeded

    def test_stop_on_error_false_skips_failing_operation(
        self, engine: GateEngine
    ) -> None:
        state = StateVector(2)
        result = engine.apply_operations(
            state,
            [("X", [0]), ("CNOT", [0, 5]), ("X", [1])],
            stop_on_error=False,
        )
        assert result is state
        stats = engine.last_stats
        assert stats.total_gates == 3
        assert stats.gates_executed == 2
        assert stats.failed_operation_index == 1
        # Both surviving X gates applied: q0 and q1 both flipped to |1>.
        assert np.isclose(state.probabilities()[0b11], 1.0)

    def test_invalid_state_type_raises_type_error(self, engine: GateEngine) -> None:
        with pytest.raises(TypeError):
            engine.apply_operations("not a statevector", [("H", [0])])


# ==========================================================================
# New feature: ExecutionStats / last_stats
# ==========================================================================
class TestExecutionStats:
    def test_apply_gate_populates_last_stats(self, engine: GateEngine) -> None:
        state = StateVector(1)
        engine.apply_gate(state, "H", targets=[0])
        stats = engine.last_stats
        assert isinstance(stats, ExecutionStats)
        assert stats.gates_executed == 1
        assert stats.total_gates == 1
        assert stats.succeeded
        assert stats.execution_time >= 0.0

    def test_apply_operations_populates_last_stats(self, engine: GateEngine) -> None:
        state = StateVector(2)
        engine.apply_operations(state, [("H", [0]), ("CNOT", [0, 1])])
        stats = engine.last_stats
        assert stats.gates_executed == 2
        assert stats.total_gates == 2
        assert stats.succeeded

    def test_stats_str_reports_ok_status(self) -> None:
        stats = ExecutionStats(execution_time=0.001, gates_executed=2, total_gates=2)
        assert "2/2" in str(stats)
        assert "ok" in str(stats)

    def test_stats_str_reports_failure_status(self) -> None:
        stats = ExecutionStats(
            execution_time=0.001,
            gates_executed=1,
            total_gates=2,
            failed_operation_index=1,
        )
        assert "failed at #1" in str(stats)
        assert stats.succeeded is False

    def test_two_engines_have_independent_stats(self) -> None:
        engine_a = GateEngine()
        engine_b = GateEngine()
        state = StateVector(1)
        engine_a.apply_gate(state, "H", targets=[0])
        assert engine_a.last_stats is not None
        assert engine_b.last_stats is None


# ==========================================================================
# New feature: generic N-qubit dispatch fallback
# ==========================================================================
class TestGenericArityDispatch:
    def _make_identity_gate(self, num_qubits: int) -> Gate:
        dim = 2 ** num_qubits
        return Gate(
            f"Identity{num_qubits}",
            f"I{num_qubits}",
            np.eye(dim, dtype=complex),
            num_qubits,
            "test-only identity gate exercising the generic dispatch path",
        )

    def test_four_qubit_gate_dispatches_without_dedicated_method(self) -> None:
        engine = GateEngine(max_qubits=4)
        state = StateVector(4)
        gate = self._make_identity_gate(4)

        # Sanity check: no apply_four_qubit_gate exists on GateEngine,
        # yet apply_gate must still succeed via the generic fallback.
        assert not hasattr(engine, "apply_four_qubit_gate")
        engine.apply_gate(state, gate, targets=[0, 1, 2, 3])

        expected = np.zeros(16, dtype=complex)
        expected[0] = 1.0
        assert np.allclose(state.amplitudes, expected)

    def test_gate_exceeding_max_qubits_raises_unsupported_arity(self) -> None:
        engine = GateEngine(max_qubits=2)
        state = StateVector(2)
        gate = self._make_identity_gate(4)
        with pytest.raises(UnsupportedGateArityError):
            engine.apply_gate(state, gate, targets=[0, 1, 2, 3])


# ==========================================================================
# New feature: verbose logging trace
# ==========================================================================
class TestVerboseLogging:
    def test_verbose_engine_logs_at_info_level(self, caplog) -> None:
        engine = GateEngine(verbose=True)
        state = StateVector(1)
        with caplog.at_level(logging.INFO, logger="simulator.gate_engine"):
            engine.apply_gate(state, "H", targets=[0])
        messages = [record.message for record in caplog.records]
        assert any("Applying H gate" in message for message in messages)
        assert any("Execution complete" in message for message in messages)

    def test_non_verbose_engine_logs_at_debug_level(self, caplog) -> None:
        engine = GateEngine(verbose=False)
        state = StateVector(1)
        with caplog.at_level(logging.INFO, logger="simulator.gate_engine"):
            engine.apply_gate(state, "H", targets=[0])
        # Nothing should surface at INFO when verbose=False.
        assert caplog.records == []

    def test_apply_operations_logs_batch_summary(self, caplog) -> None:
        engine = GateEngine(verbose=True)
        state = StateVector(2)
        with caplog.at_level(logging.INFO, logger="simulator.gate_engine"):
            engine.apply_operations(state, [("H", [0]), ("CNOT", [0, 1])])
        messages = [record.message for record in caplog.records]
        assert any("Executing batch of 2 operation" in message for message in messages)
        assert any("2/2 gate(s) applied" in message for message in messages)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
