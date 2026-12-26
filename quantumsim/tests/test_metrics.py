"""test_metrics.py

Test suite for :mod:`metrics`.

Run with::

    pytest test_metrics.py -v

Organized into one test class per area of ``metrics.py``, roughly
mirroring the module's own section headers, so a failing area is easy
to locate. Uses plain tuple/mapping/attribute-object fixtures instead
of importing ``simulator.circuit``/``simulator.simulator`` directly,
to exercise (and document) every duck-typed input shape
``metrics.py`` accepts, independent of the rest of QuantumSim.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pytest

import metrics


# ==========================================================================
# Shared fixtures / helpers
# ==========================================================================
@dataclass(frozen=True)
class _FakeOperation:
    """Attribute-based operation, mirroring ``CircuitOperation``'s shape."""

    gate_name: str
    targets: tuple
    controls: tuple = ()
    theta: Optional[float] = None


class _FakeCircuit:
    """Object-based circuit, mirroring ``simulator.circuit.Circuit``'s shape."""

    def __init__(self, num_qubits, operations):
        self.num_qubits = num_qubits
        self.operations = operations


def _bell_circuit_ops():
    """Returns raw-tuple operations for an H + CNOT Bell-state circuit."""
    return [("H", [0]), ("CNOT", [1], [0])]


def _bell_state_amplitudes():
    """Returns the |00> + |11> Bell state amplitude vector (normalized)."""
    return np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)


# ==========================================================================
# Exceptions
# ==========================================================================
class TestExceptionHierarchy:
    def test_invalid_input_error_is_a_metrics_error(self):
        assert issubclass(metrics.InvalidMetricsInputError, metrics.MetricsError)

    def test_calculation_error_is_a_metrics_error(self):
        assert issubclass(metrics.MetricsCalculationError, metrics.MetricsError)


# ==========================================================================
# Entropy / probability utilities
# ==========================================================================
class TestShannonEntropy:
    def test_deterministic_distribution_has_zero_entropy(self):
        assert metrics.shannon_entropy([1.0, 0.0]) == 0.0

    def test_uniform_two_state_distribution_has_one_bit_of_entropy(self):
        assert math.isclose(metrics.shannon_entropy([0.5, 0.5]), 1.0, abs_tol=1e-9)

    def test_uniform_four_state_distribution_has_two_bits_of_entropy(self):
        assert math.isclose(
            metrics.shannon_entropy([0.25, 0.25, 0.25, 0.25]), 2.0, abs_tol=1e-9
        )

    def test_empty_distribution_returns_zero(self):
        assert metrics.shannon_entropy([]) == 0.0

    def test_ignores_zero_probabilities_safely(self):
        # Should not raise (0 * log(0) would otherwise be NaN).
        result = metrics.shannon_entropy([0.5, 0.5, 0.0, 0.0])
        assert math.isclose(result, 1.0, abs_tol=1e-9)

    def test_never_returns_signed_negative_zero(self):
        result = metrics.shannon_entropy([1.0, 0.0])
        assert math.copysign(1.0, result) == 1.0

    def test_rejects_negative_probability(self):
        with pytest.raises(metrics.InvalidMetricsInputError):
            metrics.shannon_entropy([1.5, -0.5])

    def test_rejects_nan(self):
        with pytest.raises(metrics.InvalidMetricsInputError):
            metrics.shannon_entropy([float("nan"), 0.5])

    def test_rejects_infinity(self):
        with pytest.raises(metrics.InvalidMetricsInputError):
            metrics.shannon_entropy([float("inf"), 0.5])

    def test_alternate_base_natural_log(self):
        # Entropy in nats should differ from entropy in bits by ln(2).
        bits = metrics.shannon_entropy([0.5, 0.5], base=2.0)
        nats = metrics.shannon_entropy([0.5, 0.5], base=math.e)
        assert math.isclose(nats, bits * math.log(2.0), abs_tol=1e-9)


class TestIsNormalizedDistribution:
    def test_normalized_distribution_is_true(self):
        assert metrics.is_normalized_distribution([0.5, 0.5]) is True

    def test_non_normalized_distribution_is_false(self):
        assert metrics.is_normalized_distribution([0.5, 0.2]) is False

    def test_within_tolerance_counts_as_normalized(self):
        assert metrics.is_normalized_distribution([0.5, 0.5 + 1e-12]) is True


# ==========================================================================
# Circuit metrics
# ==========================================================================
class TestComputeCircuitMetrics:
    def test_none_circuit_raises(self):
        with pytest.raises(metrics.InvalidMetricsInputError):
            metrics.compute_circuit_metrics(None)

    def test_empty_operation_list_requires_explicit_num_qubits(self):
        with pytest.raises(metrics.InvalidMetricsInputError):
            metrics.compute_circuit_metrics([])

    def test_empty_circuit_with_explicit_num_qubits(self):
        result = metrics.compute_circuit_metrics([], num_qubits=3)
        assert result.gate_count == 0
        assert result.circuit_depth == 0
        assert result.active_qubits == 0
        assert result.unused_qubits == 3
        assert result.utilization_percentage == 0.0
        assert result.gate_counts == {}

    def test_bell_circuit_from_raw_tuples(self):
        result = metrics.compute_circuit_metrics(_bell_circuit_ops(), num_qubits=2)
        assert result.num_qubits == 2
        assert result.gate_count == 2
        assert result.circuit_depth == 2
        assert result.single_qubit_gates == 1
        assert result.multi_qubit_gates == 1
        assert result.parameterized_gates == 0
        assert result.unique_gate_types == 2
        assert result.active_qubits == 2
        assert result.unused_qubits == 0
        assert result.utilization_percentage == 100.0
        assert result.gate_counts == {"H": 1, "CNOT": 1}

    def test_bell_circuit_from_attribute_object(self):
        ops = [_FakeOperation("H", (0,)), _FakeOperation("CNOT", (1,), controls=(0,))]
        circuit = _FakeCircuit(2, ops)
        result = metrics.compute_circuit_metrics(circuit)
        assert result.gate_count == 2
        assert result.multi_qubit_gates == 1

    def test_bell_circuit_from_mapping_operations(self):
        ops = [
            {"gate": "H", "targets": [0]},
            {"gate": "CNOT", "targets": [1], "controls": [0]},
        ]
        result = metrics.compute_circuit_metrics(ops, num_qubits=2)
        assert result.gate_count == 2
        assert result.gate_counts == {"H": 1, "CNOT": 1}

    def test_parameterized_gate_is_counted(self):
        ops = [("RX", [0], (), 1.5708)]
        result = metrics.compute_circuit_metrics(ops, num_qubits=1)
        assert result.parameterized_gates == 1
        assert result.single_qubit_gates == 1

    def test_unused_qubit_is_detected(self):
        ops = [("H", [0])]
        result = metrics.compute_circuit_metrics(ops, num_qubits=3)
        assert result.active_qubits == 1
        assert result.unused_qubits == 2
        assert math.isclose(result.utilization_percentage, 33.333333, abs_tol=1e-4)

    def test_out_of_range_qubit_raises(self):
        ops = [("H", [5])]
        with pytest.raises(metrics.InvalidMetricsInputError):
            metrics.compute_circuit_metrics(ops, num_qubits=2)

    def test_conflicting_num_qubits_raises(self):
        circuit = _FakeCircuit(2, [_FakeOperation("H", (0,))])
        with pytest.raises(metrics.InvalidMetricsInputError):
            metrics.compute_circuit_metrics(circuit, num_qubits=4)

    def test_malformed_operation_shape_raises(self):
        with pytest.raises(metrics.InvalidMetricsInputError):
            metrics.compute_circuit_metrics([object()], num_qubits=2)

    def test_operation_with_no_targets_raises(self):
        with pytest.raises(metrics.InvalidMetricsInputError):
            metrics.compute_circuit_metrics([("H", [])], num_qubits=1)

    def test_parallel_layers_are_packed_into_shared_depth(self):
        # H on qubit 0 and H on qubit 1 act on disjoint qubits and should
        # be scheduled into the same layer -> depth 1, not 2.
        ops = [("H", [0]), ("H", [1])]
        result = metrics.compute_circuit_metrics(ops, num_qubits=2)
        assert result.circuit_depth == 1

    def test_maximum_supported_qubits(self):
        ops = [("H", [q]) for q in range(metrics.MAX_SUPPORTED_QUBITS)]
        result = metrics.compute_circuit_metrics(ops, num_qubits=metrics.MAX_SUPPORTED_QUBITS)
        assert result.num_qubits == metrics.MAX_SUPPORTED_QUBITS
        assert result.active_qubits == metrics.MAX_SUPPORTED_QUBITS


class TestGateStatistics:
    def test_gate_frequency_counts_correctly(self):
        ops = [("H", [0]), ("H", [1]), ("CNOT", [1], [0])]
        freq = metrics.compute_gate_frequency(ops, num_qubits=2)
        assert freq == {"H": 2, "CNOT": 1}

    def test_most_common_gate(self):
        freq = {"H": 2, "CNOT": 1}
        assert metrics.most_common_gate(freq) == ("H", 2)

    def test_most_common_gate_empty(self):
        assert metrics.most_common_gate({}) is None

    def test_unique_gate_types(self):
        assert metrics.unique_gate_types({"H": 2, "CNOT": 1, "X": 5}) == 3

    def test_single_vs_multi_qubit_ratio(self):
        cm = metrics.compute_circuit_metrics(
            [("H", [0]), ("H", [1]), ("CNOT", [1], [0])], num_qubits=2
        )
        assert metrics.single_vs_multi_qubit_ratio(cm) == 2.0

    def test_single_vs_multi_qubit_ratio_undefined_when_no_multi_gates(self):
        cm = metrics.compute_circuit_metrics([("H", [0])], num_qubits=1)
        assert metrics.single_vs_multi_qubit_ratio(cm) is None

    def test_average_gates_per_qubit(self):
        cm = metrics.compute_circuit_metrics(
            [("H", [0]), ("X", [0]), ("H", [1])], num_qubits=2
        )
        assert metrics.average_gates_per_qubit(cm) == 1.5


# ==========================================================================
# Execution metrics
# ==========================================================================
class TestComputeExecutionMetrics:
    def test_basic_rates(self):
        result = metrics.compute_execution_metrics(0.5, gates_executed=100, steps_executed=100)
        assert result.gates_per_second == 200.0
        assert result.average_time_per_gate == 0.005
        assert result.average_time_per_step == 0.005
        assert result.success is True

    def test_zero_execution_time_never_divides_by_zero(self):
        result = metrics.compute_execution_metrics(0.0, gates_executed=10, steps_executed=10)
        assert result.gates_per_second == 0.0

    def test_zero_gates_executed_never_divides_by_zero(self):
        result = metrics.compute_execution_metrics(1.0, gates_executed=0, steps_executed=0)
        assert result.average_time_per_gate == 0.0
        assert result.average_time_per_step == 0.0
        assert result.gates_per_second == 0.0

    def test_negative_execution_time_raises(self):
        with pytest.raises(metrics.InvalidMetricsInputError):
            metrics.compute_execution_metrics(-1.0, gates_executed=1, steps_executed=1)

    def test_nan_execution_time_raises(self):
        with pytest.raises(metrics.InvalidMetricsInputError):
            metrics.compute_execution_metrics(float("nan"), gates_executed=1, steps_executed=1)

    def test_negative_gates_executed_raises(self):
        with pytest.raises(metrics.InvalidMetricsInputError):
            metrics.compute_execution_metrics(1.0, gates_executed=-1, steps_executed=1)

    def test_non_int_gates_executed_raises(self):
        with pytest.raises(metrics.InvalidMetricsInputError):
            metrics.compute_execution_metrics(1.0, gates_executed=1.5, steps_executed=1)

    def test_negative_peak_memory_raises(self):
        with pytest.raises(metrics.InvalidMetricsInputError):
            metrics.compute_execution_metrics(1.0, gates_executed=1, steps_executed=1, peak_memory=-5)

    def test_peak_memory_is_preserved(self):
        result = metrics.compute_execution_metrics(
            1.0, gates_executed=1, steps_executed=1, peak_memory=2048
        )
        assert result.peak_memory == 2048

    def test_failure_flag_is_preserved(self):
        result = metrics.compute_execution_metrics(
            0.1, gates_executed=3, steps_executed=3, success=False
        )
        assert result.success is False


class TestComputeExecutionMetricsFromStats:
    def test_builds_from_simulator_style_dict(self):
        stats = {
            "execution_time_seconds": 0.25,
            "num_gates": 50,
            "steps_executed": 50,
            "memory_usage_bytes": 1024,
        }
        result = metrics.compute_execution_metrics_from_stats(stats)
        assert result.execution_time == 0.25
        assert result.gates_executed == 50
        assert result.peak_memory == 1024

    def test_missing_execution_time_raises(self):
        with pytest.raises(metrics.InvalidMetricsInputError):
            metrics.compute_execution_metrics_from_stats({"num_gates": 1})

    def test_none_stats_raises(self):
        with pytest.raises(metrics.InvalidMetricsInputError):
            metrics.compute_execution_metrics_from_stats(None)


# ==========================================================================
# State vector metrics
# ==========================================================================
class TestComputeStateMetrics:
    def test_basis_state_zero(self):
        result = metrics.compute_state_metrics(np.array([1.0, 0.0]))
        assert result.most_probable_state == "|0>"
        assert result.entropy == 0.0
        assert result.nonzero_amplitudes == 1
        assert result.purity == 1.0

    def test_plus_state_has_one_bit_of_entropy(self):
        amplitudes = np.array([1.0, 1.0]) / np.sqrt(2)
        result = metrics.compute_state_metrics(amplitudes)
        assert math.isclose(result.entropy, 1.0, abs_tol=1e-9)
        assert result.nonzero_amplitudes == 2

    def test_bell_state(self):
        result = metrics.compute_state_metrics(_bell_state_amplitudes())
        assert result.state_dimension == 4
        assert result.num_qubits == 2
        assert result.nonzero_amplitudes == 2
        assert math.isclose(result.max_probability, 0.5, abs_tol=1e-9)
        assert math.isclose(result.min_probability, 0.5, abs_tol=1e-9)

    def test_input_array_is_not_mutated(self):
        original = np.array([1.0, 0.0])
        snapshot = original.copy()
        metrics.compute_state_metrics(original)
        assert np.array_equal(original, snapshot)

    def test_none_amplitudes_raises(self):
        with pytest.raises(metrics.InvalidMetricsInputError):
            metrics.compute_state_metrics(None)

    def test_empty_amplitudes_raises(self):
        with pytest.raises(metrics.InvalidMetricsInputError):
            metrics.compute_state_metrics(np.array([]))

    def test_non_power_of_two_length_raises(self):
        with pytest.raises(metrics.InvalidMetricsInputError):
            metrics.compute_state_metrics(np.array([1.0, 0.0, 0.0]))

    def test_nan_amplitude_raises(self):
        with pytest.raises(metrics.InvalidMetricsInputError):
            metrics.compute_state_metrics(np.array([float("nan"), 0.0]))

    def test_infinite_amplitude_raises(self):
        with pytest.raises(metrics.InvalidMetricsInputError):
            metrics.compute_state_metrics(np.array([float("inf"), 0.0]))

    def test_maximum_supported_qubits(self):
        dimension = 2 ** metrics.MAX_SUPPORTED_QUBITS
        amplitudes = np.zeros(dimension, dtype=complex)
        amplitudes[0] = 1.0
        result = metrics.compute_state_metrics(amplitudes)
        assert result.num_qubits == metrics.MAX_SUPPORTED_QUBITS


# ==========================================================================
# Probability metrics
# ==========================================================================
class TestComputeProbabilityMetrics:
    def test_uniform_two_state_mapping(self):
        result = metrics.compute_probability_metrics({"|00>": 0.5, "|11>": 0.5})
        assert result.number_of_states == 2
        assert result.nonzero_states == 2
        assert math.isclose(result.entropy, 1.0, abs_tol=1e-9)
        assert result.normalization_error == 0.0
        assert result.most_probable_state in {"|00>", "|11>"}

    def test_plain_sequence_gets_default_labels(self):
        result = metrics.compute_probability_metrics([0.7, 0.3])
        assert result.most_probable_state == "state_0"

    def test_mean_and_std(self):
        result = metrics.compute_probability_metrics([0.25, 0.25, 0.25, 0.25])
        assert math.isclose(result.average_probability, 0.25, abs_tol=1e-9)
        assert math.isclose(result.std_probability, 0.0, abs_tol=1e-9)

    def test_normalization_error_is_reported_not_rejected(self):
        result = metrics.compute_probability_metrics([0.5, 0.2])
        assert math.isclose(result.normalization_error, 0.3, abs_tol=1e-9)

    def test_tiny_negative_noise_is_clamped_not_rejected(self):
        result = metrics.compute_probability_metrics([1.0000000001, -1e-12])
        assert result.min_probability >= 0.0

    def test_none_input_raises(self):
        with pytest.raises(metrics.InvalidMetricsInputError):
            metrics.compute_probability_metrics(None)

    def test_empty_input_raises(self):
        with pytest.raises(metrics.InvalidMetricsInputError):
            metrics.compute_probability_metrics([])

    def test_nan_probability_raises(self):
        with pytest.raises(metrics.InvalidMetricsInputError):
            metrics.compute_probability_metrics([float("nan"), 0.5])

    def test_infinite_probability_raises(self):
        with pytest.raises(metrics.InvalidMetricsInputError):
            metrics.compute_probability_metrics([float("inf"), 0.5])

    def test_meaningfully_negative_probability_raises(self):
        with pytest.raises(metrics.InvalidMetricsInputError):
            metrics.compute_probability_metrics([1.5, -0.5])

    def test_min_probability_ignores_zero_states(self):
        result = metrics.compute_probability_metrics([0.9, 0.1, 0.0])
        assert math.isclose(result.min_probability, 0.1, abs_tol=1e-9)


# ==========================================================================
# Complexity score
# ==========================================================================
class TestComputeComplexityScore:
    def _metrics(self, **overrides):
        base = dict(
            num_qubits=2,
            gate_count=2,
            circuit_depth=2,
            single_qubit_gates=1,
            multi_qubit_gates=1,
            parameterized_gates=0,
            unique_gate_types=2,
            active_qubits=2,
            unused_qubits=0,
            utilization_percentage=100.0,
        )
        base.update(overrides)
        return metrics.CircuitMetrics(**base)

    def test_default_weights_formula(self):
        cm = self._metrics()
        score = metrics.compute_complexity_score(cm)
        expected = (
            2 * 1.0  # gate_count
            + 2 * 2.0  # circuit_depth
            + 1 * 3.0  # multi_qubit_gates
            + 0 * 1.5  # parameterized_gates
            + 2 * 1.0  # num_qubits
        )
        assert math.isclose(score.total_score, expected, abs_tol=1e-9)

    def test_custom_weights_override_defaults(self):
        cm = self._metrics()
        score = metrics.compute_complexity_score(cm, weights={"gate_count": 10.0})
        assert score.weights["gate_count"] == 10.0
        assert score.weights["circuit_depth"] == metrics.DEFAULT_COMPLEXITY_WEIGHTS["circuit_depth"]

    def test_empty_circuit_has_zero_score(self):
        cm = self._metrics(
            gate_count=0, circuit_depth=0, single_qubit_gates=0,
            multi_qubit_gates=0, parameterized_gates=0, unique_gate_types=0,
            active_qubits=0, unused_qubits=2, utilization_percentage=0.0,
        )
        score = metrics.compute_complexity_score(cm)
        # num_qubits still contributes.
        assert score.total_score == cm.num_qubits * metrics.DEFAULT_COMPLEXITY_WEIGHTS["num_qubits"]

    def test_breakdown_sums_to_total(self):
        cm = self._metrics(gate_count=5, circuit_depth=3, multi_qubit_gates=2, parameterized_gates=1)
        score = metrics.compute_complexity_score(cm)
        assert math.isclose(sum(score.breakdown.values()), score.total_score, abs_tol=1e-9)


# ==========================================================================
# Circuit comparison / optimization metrics
# ==========================================================================
class TestCompareCircuits:
    def test_gate_and_depth_reduction(self):
        before = metrics.compute_circuit_metrics(
            [("H", [0]), ("X", [0]), ("H", [1]), ("CNOT", [1], [0])], num_qubits=2
        )
        after = metrics.compute_circuit_metrics([("H", [0]), ("CNOT", [1], [0])], num_qubits=2)
        result = metrics.compare_circuits(before, after)
        assert result.gates_removed == 2
        assert math.isclose(result.gate_reduction_percentage, 50.0, abs_tol=1e-9)
        assert result.depth_reduction >= 0

    def test_regression_reports_negative_reduction(self):
        smaller = metrics.compute_circuit_metrics([("H", [0])], num_qubits=1)
        bigger = metrics.compute_circuit_metrics([("H", [0]), ("X", [0])], num_qubits=1)
        result = metrics.compare_circuits(smaller, bigger)
        assert result.gates_removed == -1
        assert result.gate_reduction_percentage < 0

    def test_zero_original_gate_count_never_divides_by_zero(self):
        empty = metrics.compute_circuit_metrics([], num_qubits=1)
        other = metrics.compute_circuit_metrics([("H", [0])], num_qubits=1)
        result = metrics.compare_circuits(empty, other)
        assert result.gate_reduction_percentage == 0.0
        assert result.depth_reduction_percentage == 0.0

    def test_none_arguments_raise(self):
        cm = metrics.compute_circuit_metrics([("H", [0])], num_qubits=1)
        with pytest.raises(metrics.InvalidMetricsInputError):
            metrics.compare_circuits(None, cm)
        with pytest.raises(metrics.InvalidMetricsInputError):
            metrics.compare_circuits(cm, None)


# ==========================================================================
# Simulation comparison
# ==========================================================================
class TestCompareSimulations:
    def test_execution_time_delta(self):
        exec_a = metrics.compute_execution_metrics(1.0, gates_executed=10, steps_executed=10)
        exec_b = metrics.compute_execution_metrics(0.5, gates_executed=10, steps_executed=10)
        result = metrics.compare_simulations(
            metrics.SimulationSnapshot(execution_metrics=exec_a),
            metrics.SimulationSnapshot(execution_metrics=exec_b),
        )
        assert math.isclose(result.execution_time_delta, -0.5, abs_tol=1e-9)

    def test_missing_data_on_one_side_leaves_field_none(self):
        exec_a = metrics.compute_execution_metrics(1.0, gates_executed=10, steps_executed=10)
        result = metrics.compare_simulations(
            metrics.SimulationSnapshot(execution_metrics=exec_a),
            metrics.SimulationSnapshot(),
        )
        assert result.execution_time_delta is None

    def test_probability_distributions_match(self):
        probs = {"|00>": 0.5, "|11>": 0.5}
        result = metrics.compare_simulations(
            metrics.SimulationSnapshot(probabilities=probs),
            metrics.SimulationSnapshot(probabilities=dict(probs)),
        )
        assert result.probability_distributions_match is True
        assert result.max_probability_difference == 0.0

    def test_probability_distributions_mismatch(self):
        result = metrics.compare_simulations(
            metrics.SimulationSnapshot(probabilities={"|00>": 0.5, "|11>": 0.5}),
            metrics.SimulationSnapshot(probabilities={"|00>": 0.9, "|11>": 0.1}),
        )
        assert result.probability_distributions_match is False
        assert math.isclose(result.max_probability_difference, 0.4, abs_tol=1e-9)

    def test_none_arguments_raise(self):
        snapshot = metrics.SimulationSnapshot()
        with pytest.raises(metrics.InvalidMetricsInputError):
            metrics.compare_simulations(None, snapshot)


# ==========================================================================
# MetricAnalyzer / serialization
# ==========================================================================
class TestMetricAnalyzer:
    def _full_analyzer(self) -> metrics.MetricAnalyzer:
        cm = metrics.compute_circuit_metrics(_bell_circuit_ops(), num_qubits=2)
        em = metrics.compute_execution_metrics(0.1, gates_executed=2, steps_executed=2)
        sm = metrics.compute_state_metrics(_bell_state_amplitudes())
        pm = metrics.compute_probability_metrics({"|00>": 0.5, "|11>": 0.5})
        score = metrics.compute_complexity_score(cm)
        return metrics.MetricAnalyzer(
            circuit_metrics=cm,
            execution_metrics=em,
            state_metrics=sm,
            probability_metrics=pm,
            complexity_score=score,
        )

    def test_summary_includes_only_populated_sections(self):
        cm = metrics.compute_circuit_metrics(_bell_circuit_ops(), num_qubits=2)
        analyzer = metrics.MetricAnalyzer(circuit_metrics=cm)
        summary = analyzer.summary()
        assert set(summary.keys()) == {"circuit"}

    def test_summary_with_everything_populated(self):
        analyzer = self._full_analyzer()
        summary = analyzer.summary()
        assert set(summary.keys()) == {
            "circuit", "execution", "state", "probability", "complexity"
        }

    def test_to_dict_includes_schema_version(self):
        analyzer = self._full_analyzer()
        data = analyzer.to_dict()
        assert data["schema_version"] == metrics.SCHEMA_VERSION

    def test_to_dict_is_json_serializable_without_numpy_types(self):
        analyzer = self._full_analyzer()
        # json.dumps will raise TypeError if any numpy scalar/array leaked
        # through into the dict.
        payload = json.dumps(analyzer.to_dict())
        assert isinstance(payload, str)

    def test_json_round_trip_preserves_values(self):
        analyzer = self._full_analyzer()
        payload = analyzer.to_json()
        restored = metrics.MetricAnalyzer.from_json(payload)

        assert restored.circuit_metrics == analyzer.circuit_metrics
        assert restored.execution_metrics == analyzer.execution_metrics
        assert restored.state_metrics == analyzer.state_metrics
        assert restored.probability_metrics == analyzer.probability_metrics
        assert restored.complexity_score == analyzer.complexity_score

    def test_dict_round_trip_with_partial_data(self):
        cm = metrics.compute_circuit_metrics(_bell_circuit_ops(), num_qubits=2)
        analyzer = metrics.MetricAnalyzer(circuit_metrics=cm)
        restored = metrics.MetricAnalyzer.from_dict(analyzer.to_dict())
        assert restored.circuit_metrics == cm
        assert restored.execution_metrics is None
        assert restored.state_metrics is None

    def test_from_dict_rejects_non_mapping(self):
        with pytest.raises(metrics.InvalidMetricsInputError):
            metrics.MetricAnalyzer.from_dict(None)  # type: ignore[arg-type]

    def test_from_sources_builds_every_requested_metric(self):
        analyzer = metrics.MetricAnalyzer.from_sources(
            circuit=_bell_circuit_ops(),
            num_qubits=2,
            execution_time=0.2,
            gates_executed=2,
            amplitudes=_bell_state_amplitudes(),
            probabilities={"|00>": 0.5, "|11>": 0.5},
        )
        assert analyzer.circuit_metrics is not None
        assert analyzer.execution_metrics is not None
        assert analyzer.state_metrics is not None
        assert analyzer.probability_metrics is not None
        assert analyzer.complexity_score is not None

    def test_from_sources_with_no_inputs_is_empty(self):
        analyzer = metrics.MetricAnalyzer.from_sources()
        assert analyzer.summary() == {}

    def test_repr_lists_populated_sections(self):
        cm = metrics.compute_circuit_metrics(_bell_circuit_ops(), num_qubits=2)
        analyzer = metrics.MetricAnalyzer(circuit_metrics=cm)
        assert "circuit" in repr(analyzer)
        assert "execution" not in repr(analyzer)


# ==========================================================================
# Optional visualization (Plotly)
# ==========================================================================
class TestVisualizationHelpers:
    """These tests are skipped automatically if Plotly is not installed,
    matching the module's own "Plotly is optional" contract.
    """

    @pytest.fixture(autouse=True)
    def _require_plotly_or_skip(self):
        pytest.importorskip("plotly")

    def test_plot_gate_frequency_returns_a_figure(self):
        figure = metrics.plot_gate_frequency({"H": 2, "CNOT": 1})
        assert figure is not None
        assert hasattr(figure, "to_dict")

    def test_plot_probability_distribution_returns_a_figure(self):
        figure = metrics.plot_probability_distribution({"|00>": 0.5, "|11>": 0.5})
        assert hasattr(figure, "to_dict")

    def test_plot_complexity_breakdown_returns_a_figure(self):
        cm = metrics.compute_circuit_metrics(_bell_circuit_ops(), num_qubits=2)
        score = metrics.compute_complexity_score(cm)
        figure = metrics.plot_complexity_breakdown(score)
        assert hasattr(figure, "to_dict")

    def test_plot_execution_time_comparison_returns_a_figure(self):
        figure = metrics.plot_execution_time_comparison({"run_a": 0.5, "run_b": 0.3})
        assert hasattr(figure, "to_dict")


class TestPlotlyMissingBehavior:
    """Verifies the *contract* (raises MetricsError, not ImportError) by
    monkeypatching the lazy import helper -- this test runs regardless of
    whether Plotly happens to be installed in the test environment.
    """

    def test_missing_plotly_raises_metrics_error(self, monkeypatch):
        class _StubMetricsError(metrics.MetricsError):
            pass

        def _boom():
            raise _StubMetricsError("plotly is not installed")

        monkeypatch.setattr(metrics, "_require_plotly", _boom)
        with pytest.raises(metrics.MetricsError):
            metrics.plot_gate_frequency({"H": 1})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
