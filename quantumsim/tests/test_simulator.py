"""test_simulator.py

Pytest suite for ``simulator.py`` (the ``QuantumSimulator`` orchestration
class).

Run with:

    pytest test_simulator.py -v

Organized by responsibility, mirroring the class's own structure:
construction, reset, circuit loading/validation, execution (run/step/
run_until), state accessors, history, statistics, summary/export, and
parameterized-gate / duck-typed-operation support.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from simulator.gates import get_gate
from simulator.simulator import (
    CircuitNotLoadedError,
    InvalidCircuitError,
    InvalidQubitError,
    QuantumSimulator,
    SimulationError,
    UnsupportedGateError,
)


# ==========================================================================
# Shared fixtures
# ==========================================================================
@pytest.fixture
def bell_circuit():
    """A two-gate circuit (H, CNOT) that produces a Bell state on 2 qubits."""
    return [("H", (0,)), ("CNOT", (0, 1))]


@pytest.fixture
def simulator_2q():
    """A freshly constructed 2-qubit simulator with no circuit loaded."""
    return QuantumSimulator(2)


# ==========================================================================
# Construction
# ==========================================================================
class TestConstruction:
    """Tests for ``QuantumSimulator.__init__``."""

    @pytest.mark.parametrize("num_qubits", [1, 2, 3, 4])
    def test_accepts_supported_qubit_counts(self, num_qubits):
        sim = QuantumSimulator(num_qubits)
        assert sim.num_qubits == num_qubits

    @pytest.mark.parametrize("num_qubits", [0, -1, 5, 10, 100])
    def test_rejects_out_of_range_qubit_counts(self, num_qubits):
        with pytest.raises(InvalidQubitError):
            QuantumSimulator(num_qubits)

    @pytest.mark.parametrize("num_qubits", [1.5, "2", None, True, 2.0])
    def test_rejects_non_integer_qubit_counts(self, num_qubits):
        with pytest.raises(InvalidQubitError):
            QuantumSimulator(num_qubits)

    def test_initial_state_is_ground_state(self, simulator_2q):
        amplitudes = simulator_2q.amplitudes()
        assert amplitudes[0] == pytest.approx(1.0)
        assert np.allclose(amplitudes[1:], 0.0)

    def test_max_qubits_constant_matches_project_scope(self):
        assert QuantumSimulator.MAX_QUBITS == 4


# ==========================================================================
# reset()
# ==========================================================================
class TestReset:
    """Tests for ``QuantumSimulator.reset``."""

    def test_reset_restores_ground_state(self, simulator_2q, bell_circuit):
        simulator_2q.load_circuit(bell_circuit)
        simulator_2q.run()
        simulator_2q.reset()
        assert simulator_2q.amplitudes()[0] == pytest.approx(1.0)

    def test_reset_clears_history(self, simulator_2q, bell_circuit):
        simulator_2q.load_circuit(bell_circuit)
        simulator_2q.run()
        assert simulator_2q.history()
        simulator_2q.reset()
        assert simulator_2q.history() == []

    def test_reset_clears_step_counter(self, simulator_2q, bell_circuit):
        simulator_2q.load_circuit(bell_circuit)
        simulator_2q.step()
        simulator_2q.reset()
        assert simulator_2q.statistics()["steps_executed"] == 0

    def test_reset_keeps_circuit_loaded(self, simulator_2q, bell_circuit):
        simulator_2q.load_circuit(bell_circuit)
        simulator_2q.reset()
        final = simulator_2q.run()  # should not require load_circuit again
        assert final.probabilities()[0] == pytest.approx(0.5)


# ==========================================================================
# load_circuit()
# ==========================================================================
class TestLoadCircuit:
    """Tests for ``QuantumSimulator.load_circuit`` and its validation rules."""

    def test_loads_valid_circuit(self, simulator_2q, bell_circuit):
        simulator_2q.load_circuit(bell_circuit)
        assert simulator_2q.statistics()["num_gates"] == 2

    def test_reload_resets_previous_execution(self, simulator_2q, bell_circuit):
        simulator_2q.load_circuit(bell_circuit)
        simulator_2q.run()
        simulator_2q.load_circuit(bell_circuit)
        assert simulator_2q.history() == []
        assert simulator_2q.statistics()["steps_executed"] == 0

    def test_rejects_empty_circuit(self, simulator_2q):
        with pytest.raises(InvalidCircuitError):
            simulator_2q.load_circuit([])

    def test_rejects_unsupported_gate_name(self, simulator_2q):
        with pytest.raises(UnsupportedGateError):
            simulator_2q.load_circuit([("NOPE", (0,))])

    def test_rejects_qubit_index_out_of_range(self, simulator_2q):
        with pytest.raises(InvalidCircuitError):
            simulator_2q.load_circuit([("H", (5,))])

    def test_rejects_duplicate_targets(self, simulator_2q):
        with pytest.raises(InvalidCircuitError):
            simulator_2q.load_circuit([("SWAP", (0, 0))])

    def test_rejects_duplicate_controls(self):
        sim = QuantumSimulator(3)
        with pytest.raises(InvalidCircuitError):
            sim.load_circuit(
                [{"gate": "CCX", "targets": (2,), "controls": (0, 0)}]
            )

    def test_rejects_control_equal_to_target(self, simulator_2q):
        with pytest.raises(InvalidCircuitError):
            simulator_2q.load_circuit(
                [{"gate": "CNOT", "targets": (1,), "controls": (1,)}]
            )

    def test_rejects_non_integer_qubit_index(self, simulator_2q):
        with pytest.raises(InvalidCircuitError):
            simulator_2q.load_circuit([("H", (0.5,))])

    def test_rejects_malformed_operation_sequence(self, simulator_2q):
        with pytest.raises(InvalidCircuitError):
            simulator_2q.load_circuit([("H", (0,), (), "extra")])

    def test_rejects_operation_missing_gate_and_targets(self, simulator_2q):
        with pytest.raises(InvalidCircuitError):
            simulator_2q.load_circuit([{"unrelated": "field"}])

    def test_rejects_gate_dimension_mismatch(self, simulator_2q):
        # H is a 2x2 (1-qubit) gate; applying it to two qubits is invalid.
        with pytest.raises(InvalidCircuitError):
            simulator_2q.load_circuit([("H", (0, 1))])

    def test_rejects_mismatched_circuit_num_qubits(self, simulator_2q):
        class FakeCircuit:
            num_qubits = 3
            operations = [("H", (0,))]

        with pytest.raises(InvalidCircuitError):
            simulator_2q.load_circuit(FakeCircuit())

    def test_rejects_non_numeric_theta(self):
        sim = QuantumSimulator(1)
        with pytest.raises(UnsupportedGateError):
            sim.load_circuit(
                [{"gate": "RX", "targets": (0,), "params": {"theta": "oops"}}]
            )

    def test_rejects_non_finite_theta(self):
        sim = QuantumSimulator(1)
        with pytest.raises(UnsupportedGateError):
            sim.load_circuit(
                [{"gate": "RX", "targets": (0,), "params": {"theta": float("nan")}}]
            )

    def test_accepts_object_style_operations(self):
        class Operation:
            def __init__(self, gate, targets, controls=()):
                self.gate = gate
                self.targets = targets
                self.controls = controls

        sim = QuantumSimulator(2)
        sim.load_circuit([Operation("H", (0,)), Operation("X", (1,))])
        sim.run()
        assert sim.statistics()["num_gates"] == 2

    def test_accepts_dict_style_operations(self):
        sim = QuantumSimulator(2)
        sim.load_circuit(
            [{"gate": "H", "targets": (0,)}, {"gate": "X", "targets": (1,)}]
        )
        sim.run()
        assert sim.statistics()["num_gates"] == 2

    def test_accepts_ready_made_gate_instance(self):
        h_gate = get_gate("H")
        sim = QuantumSimulator(1)
        sim.load_circuit([(h_gate, (0,))])
        probabilities = sim.run().probabilities()
        assert probabilities[0] == pytest.approx(0.5)
        assert probabilities[1] == pytest.approx(0.5)


# ==========================================================================
# run() / step() / run_until()
# ==========================================================================
class TestExecution:
    """Tests for ``run``, ``step``, and ``run_until``."""

    def test_run_without_circuit_raises(self, simulator_2q):
        with pytest.raises(CircuitNotLoadedError):
            simulator_2q.run()

    def test_step_without_circuit_raises(self, simulator_2q):
        with pytest.raises(CircuitNotLoadedError):
            simulator_2q.step()

    def test_run_until_without_circuit_raises(self, simulator_2q):
        with pytest.raises(CircuitNotLoadedError):
            simulator_2q.run_until(0)

    def test_run_produces_bell_state(self, simulator_2q, bell_circuit):
        simulator_2q.load_circuit(bell_circuit)
        probabilities = simulator_2q.run().probabilities()
        assert probabilities[0] == pytest.approx(0.5)  # |00>
        assert probabilities[3] == pytest.approx(0.5)  # |11>
        assert probabilities[1] == pytest.approx(0.0)
        assert probabilities[2] == pytest.approx(0.0)

    def test_step_executes_one_operation_at_a_time(self, simulator_2q, bell_circuit):
        simulator_2q.load_circuit(bell_circuit)
        simulator_2q.step()
        assert simulator_2q.statistics()["steps_executed"] == 1
        simulator_2q.step()
        assert simulator_2q.statistics()["steps_executed"] == 2

    def test_step_returns_state_after_that_operation(self, simulator_2q, bell_circuit):
        simulator_2q.load_circuit(bell_circuit)
        after_h = simulator_2q.step()
        assert after_h.probabilities().sum() == pytest.approx(1.0)

    def test_step_past_end_raises(self, simulator_2q, bell_circuit):
        simulator_2q.load_circuit(bell_circuit)
        simulator_2q.run()
        with pytest.raises(SimulationError):
            simulator_2q.step()

    def test_run_until_partial_execution(self, simulator_2q, bell_circuit):
        simulator_2q.load_circuit(bell_circuit)
        simulator_2q.run_until(1)
        assert simulator_2q.statistics()["steps_executed"] == 1

    def test_run_until_full_execution(self, simulator_2q, bell_circuit):
        simulator_2q.load_circuit(bell_circuit)
        simulator_2q.run_until(2)
        assert simulator_2q.statistics()["steps_executed"] == 2

    def test_run_until_zero_returns_ground_state(self, simulator_2q, bell_circuit):
        simulator_2q.load_circuit(bell_circuit)
        simulator_2q.run()
        state = simulator_2q.run_until(0)
        assert state.amplitudes[0] == pytest.approx(1.0)

    def test_run_until_rewinds_when_target_precedes_cursor(
        self, simulator_2q, bell_circuit
    ):
        simulator_2q.load_circuit(bell_circuit)
        simulator_2q.run_until(2)
        simulator_2q.run_until(1)
        assert simulator_2q.statistics()["steps_executed"] == 1

    def test_run_until_rejects_out_of_range_step(self, simulator_2q, bell_circuit):
        simulator_2q.load_circuit(bell_circuit)
        with pytest.raises(InvalidCircuitError):
            simulator_2q.run_until(99)

    def test_run_until_rejects_negative_step(self, simulator_2q, bell_circuit):
        simulator_2q.load_circuit(bell_circuit)
        with pytest.raises(InvalidCircuitError):
            simulator_2q.run_until(-1)


# ==========================================================================
# State accessors: current_state / statevector / amplitudes / probabilities /
# bloch_data
# ==========================================================================
class TestStateAccessors:
    """Tests for read-only state accessor methods."""

    def test_current_state_returns_independent_copy(self, simulator_2q, bell_circuit):
        simulator_2q.load_circuit(bell_circuit)
        simulator_2q.run()
        first = simulator_2q.current_state()
        second = simulator_2q.current_state()
        assert first is not second
        assert first == second

    def test_statevector_and_amplitudes_are_consistent(self, simulator_2q, bell_circuit):
        simulator_2q.load_circuit(bell_circuit)
        simulator_2q.run()
        assert np.allclose(simulator_2q.statevector().amplitudes, simulator_2q.amplitudes())

    def test_probabilities_sum_to_one(self, simulator_2q, bell_circuit):
        simulator_2q.load_circuit(bell_circuit)
        simulator_2q.run()
        assert sum(simulator_2q.probabilities().values()) == pytest.approx(1.0)

    def test_probabilities_keyed_by_ket_label(self, simulator_2q, bell_circuit):
        simulator_2q.load_circuit(bell_circuit)
        simulator_2q.run()
        probabilities = simulator_2q.probabilities()
        assert probabilities["|00>"] == pytest.approx(0.5)
        assert probabilities["|11>"] == pytest.approx(0.5)

    def test_bloch_data_ground_state_points_to_north_pole(self, simulator_2q):
        bloch = simulator_2q.bloch_data(0)
        assert bloch["x"] == pytest.approx(0.0, abs=1e-9)
        assert bloch["y"] == pytest.approx(0.0, abs=1e-9)
        assert bloch["z"] == pytest.approx(1.0)

    def test_bloch_data_rejects_out_of_range_qubit(self, simulator_2q):
        with pytest.raises(InvalidQubitError):
            simulator_2q.bloch_data(5)

    def test_bloch_data_rejects_non_integer_qubit(self, simulator_2q):
        with pytest.raises(InvalidQubitError):
            simulator_2q.bloch_data(1.5)


# ==========================================================================
# history()
# ==========================================================================
class TestHistory:
    """Tests for ``QuantumSimulator.history``."""

    def test_history_empty_before_execution(self, simulator_2q, bell_circuit):
        simulator_2q.load_circuit(bell_circuit)
        assert simulator_2q.history() == []

    def test_history_records_one_entry_per_step(self, simulator_2q, bell_circuit):
        simulator_2q.load_circuit(bell_circuit)
        simulator_2q.run()
        history = simulator_2q.history()
        assert len(history) == 2
        assert history[0]["step"] == 1
        assert history[0]["gate"] == "H"
        assert history[0]["targets"] == [0]
        assert history[0]["controls"] == []
        assert history[1]["step"] == 2
        assert history[1]["gate"] == "CX"
        assert history[1]["targets"] == [0, 1]

    def test_history_entries_are_json_serializable(self, simulator_2q, bell_circuit):
        simulator_2q.load_circuit(bell_circuit)
        simulator_2q.run()
        json.dumps(simulator_2q.history())  # must not raise


# ==========================================================================
# statistics()
# ==========================================================================
class TestStatistics:
    """Tests for ``QuantumSimulator.statistics``."""

    def test_statistics_before_execution(self, simulator_2q, bell_circuit):
        simulator_2q.load_circuit(bell_circuit)
        stats = simulator_2q.statistics()
        assert stats["num_qubits"] == 2
        assert stats["num_gates"] == 2
        assert stats["steps_executed"] == 0
        assert stats["execution_time_seconds"] == 0.0

    def test_statistics_gate_counts_and_depth(self):
        sim = QuantumSimulator(3)
        sim.load_circuit([("H", (0,)), ("H", (1,)), ("CCX", (0, 1, 2))])
        sim.run()
        stats = sim.statistics()
        assert stats["gate_counts"] == {"H": 2, "CCX": 1}
        assert stats["single_qubit_gate_count"] == 2
        assert stats["multi_qubit_gate_count"] == 1
        assert stats["circuit_depth"] == 2

    def test_statistics_execution_time_is_non_negative(self, simulator_2q, bell_circuit):
        simulator_2q.load_circuit(bell_circuit)
        simulator_2q.run()
        assert simulator_2q.statistics()["execution_time_seconds"] >= 0.0

    def test_statistics_memory_usage_grows_with_history(self, simulator_2q, bell_circuit):
        simulator_2q.load_circuit(bell_circuit)
        before = simulator_2q.statistics()["memory_usage_bytes"]
        simulator_2q.step()
        after = simulator_2q.statistics()["memory_usage_bytes"]
        assert after > before

    def test_statistics_steps_executed_tracks_progress(self, simulator_2q, bell_circuit):
        simulator_2q.load_circuit(bell_circuit)
        simulator_2q.step()
        assert simulator_2q.statistics()["steps_executed"] == 1


# ==========================================================================
# summary() / export_results()
# ==========================================================================
class TestSummaryAndExport:
    """Tests for ``QuantumSimulator.summary`` and ``export_results``."""

    def test_summary_contains_all_sections(self, simulator_2q, bell_circuit):
        simulator_2q.load_circuit(bell_circuit)
        simulator_2q.run()
        summary = simulator_2q.summary()
        assert "=== Circuit ===" in summary
        assert "=== Statistics ===" in summary
        assert "=== Final State ===" in summary
        assert "=== Probability Summary ===" in summary

    def test_summary_without_loaded_circuit(self, simulator_2q):
        assert "No circuit loaded." in simulator_2q.summary()

    def test_export_results_has_expected_keys(self, simulator_2q, bell_circuit):
        simulator_2q.load_circuit(bell_circuit)
        simulator_2q.run()
        results = simulator_2q.export_results()
        assert set(results.keys()) == {
            "statevector",
            "amplitudes",
            "probabilities",
            "statistics",
            "history",
            "circuit_summary",
            "unitary_matrix",
            "unitaryMatrix",
        }

    def test_export_results_is_json_serializable(self, simulator_2q, bell_circuit):
        simulator_2q.load_circuit(bell_circuit)
        simulator_2q.run()
        json.dumps(simulator_2q.export_results())  # must not raise

    def test_export_results_amplitudes_match_statevector(self, simulator_2q, bell_circuit):
        simulator_2q.load_circuit(bell_circuit)
        simulator_2q.run()
        results = simulator_2q.export_results()
        assert results["amplitudes"] == results["statevector"]["amplitudes"]


# ==========================================================================
# Parameterized gates
# ==========================================================================
class TestParameterizedGates:
    """Tests for RX/RY/RZ/PHASE gates supplied via an operation's params."""

    def test_rx_pi_flips_qubit_to_one(self):
        sim = QuantumSimulator(1)
        sim.load_circuit(
            [{"gate": "RX", "targets": (0,), "params": {"theta": math.pi}}]
        )
        probabilities = sim.run().probabilities()
        assert probabilities[1] == pytest.approx(1.0, abs=1e-9)

    def test_phase_gate_leaves_probabilities_unchanged(self):
        sim = QuantumSimulator(1)
        sim.load_circuit(
            [
                ("H", (0,)),
                {"gate": "PHASE", "targets": (0,), "params": {"theta": math.pi / 2}},
            ]
        )
        probabilities = sim.run().probabilities()
        assert probabilities[0] == pytest.approx(0.5)
        assert probabilities[1] == pytest.approx(0.5)


# ==========================================================================
# __repr__
# ==========================================================================
class TestRepr:
    """Tests for ``QuantumSimulator.__repr__``."""

    def test_repr_reflects_circuit_and_progress(self, simulator_2q, bell_circuit):
        assert "circuit_loaded=False" in repr(simulator_2q)
        simulator_2q.load_circuit(bell_circuit)
        assert "circuit_loaded=True" in repr(simulator_2q)
        assert "steps_executed=0/2" in repr(simulator_2q)
        simulator_2q.run()
        assert "steps_executed=2/2" in repr(simulator_2q)
