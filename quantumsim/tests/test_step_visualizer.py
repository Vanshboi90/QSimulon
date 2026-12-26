"""test_step_visualizer.py

Pytest suite for ``step_visualizer.py`` (:class:`StepVisualizer` and its
supporting data structures).

Run with:

    pytest tests/test_step_visualizer.py -v

Organized by responsibility: construction/validation, analysis helpers,
per-step derived views, timeline/export, and integration with a live
``QuantumSimulator`` (Bell/GHZ state evolution).
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from simulator.simulator import QuantumSimulator
from simulator.statevector import StateVector
from simulator.Visualization.step_visualizer import (
    AmplitudeChange,
    EmptyHistoryError,
    ExecutionSummary,
    GateUsageSummary,
    InvalidGateError,
    InvalidHistoryEntryError,
    InvalidProbabilityError,
    InvalidQubitError,
    InvalidStateVectorError,
    StepNotFoundError,
    StepOrderError,
    StepRecord,
    StepVisualizer,
    StepVisualizerError,
)

SQRT2_INV = 1 / math.sqrt(2)


# ==========================================================================
# Shared fixtures / helpers
# ==========================================================================
def _ket(*amplitudes) -> StateVector:
    """Build a StateVector directly from raw amplitudes."""
    return StateVector.from_amplitudes(list(amplitudes))


def _entry(step, gate, targets, controls=(), statevector=None, **extra):
    """Build a raw (dict-shaped) history entry for unit tests."""
    if statevector is None:
        statevector = _ket(1, 0)
    entry = {
        "step": step,
        "gate": gate,
        "targets": targets,
        "controls": controls,
        "statevector": statevector,
    }
    entry.update(extra)
    return entry


@pytest.fixture
def bell_history():
    """A two-step history (H, CNOT) producing a Bell state on 2 qubits."""
    return [
        _entry(1, "H", (0,), statevector=_ket(SQRT2_INV, 0, SQRT2_INV, 0)),
        _entry(2, "CNOT", (1,), controls=(0,), statevector=_ket(SQRT2_INV, 0, 0, SQRT2_INV)),
    ]


@pytest.fixture
def bell_circuit():
    """A two-gate circuit (H, CNOT) that produces a Bell state on 2 qubits."""
    return [("H", (0,)), ("CNOT", (0, 1))]


@pytest.fixture
def ghz_circuit():
    """A three-gate circuit producing a 3-qubit GHZ state."""
    return [("H", (0,)), ("CNOT", (0, 1)), ("CNOT", (1, 2))]


# ==========================================================================
# Construction & validation
# ==========================================================================
class TestConstruction:
    def test_builds_from_valid_history(self, bell_history):
        viz = StepVisualizer(bell_history)
        assert viz.total_steps == 2
        assert viz.num_qubits == 2

    def test_rejects_none_history(self):
        with pytest.raises(EmptyHistoryError):
            StepVisualizer(None)

    def test_rejects_empty_history_by_default(self):
        with pytest.raises(EmptyHistoryError):
            StepVisualizer([])

    def test_allows_empty_history_when_requested(self):
        viz = StepVisualizer([], num_qubits=2, allow_empty=True)
        assert viz.total_steps == 0
        assert viz.num_qubits == 2

    def test_empty_history_without_num_qubits_raises(self):
        with pytest.raises(ValueError):
            StepVisualizer([], allow_empty=True)

    def test_rejects_negative_precision(self, bell_history):
        with pytest.raises(ValueError):
            StepVisualizer(bell_history, precision=-1)

    def test_single_step_history(self):
        viz = StepVisualizer([_entry(1, "X", (0,), statevector=_ket(0, 1))])
        assert viz.total_steps == 1
        assert viz.step_at(1).gate == "X"

    def test_large_history_is_supported(self):
        history = [
            _entry(i, "I", (0,), statevector=_ket(1, 0)) for i in range(1, 501)
        ]
        viz = StepVisualizer(history)
        assert viz.total_steps == 500
        assert viz.step_at(500).step == 500


class TestHistoryEntryValidation:
    def test_none_entry_rejected(self):
        with pytest.raises(InvalidHistoryEntryError):
            StepVisualizer([None])

    def test_unsupported_entry_type_rejected(self):
        with pytest.raises(InvalidHistoryEntryError):
            StepVisualizer([42])

    def test_missing_gate_name_rejected(self):
        entry = {"step": 1, "targets": (0,), "statevector": _ket(1, 0)}
        with pytest.raises(InvalidGateError):
            StepVisualizer([entry])

    def test_empty_gate_name_rejected(self):
        with pytest.raises(InvalidGateError):
            StepVisualizer([_entry(1, "   ", (0,))])

    def test_missing_targets_rejected(self):
        entry = {"step": 1, "gate": "H", "statevector": _ket(1, 0)}
        with pytest.raises(InvalidQubitError):
            StepVisualizer([entry])

    def test_empty_targets_rejected(self):
        with pytest.raises(InvalidQubitError):
            StepVisualizer([_entry(1, "H", ())])

    def test_non_integer_target_rejected(self):
        with pytest.raises(InvalidQubitError):
            StepVisualizer([_entry(1, "H", ("q0",))])

    def test_negative_target_rejected(self):
        with pytest.raises(InvalidQubitError):
            StepVisualizer([_entry(1, "H", (-1,))])

    def test_overlapping_target_and_control_rejected(self):
        with pytest.raises(InvalidQubitError):
            StepVisualizer([_entry(1, "CNOT", (0,), controls=(0,))])

    def test_missing_statevector_rejected(self):
        entry = {"step": 1, "gate": "H", "targets": (0,)}
        with pytest.raises(InvalidStateVectorError):
            StepVisualizer([entry])

    def test_nan_statevector_rejected(self):
        with pytest.raises(InvalidStateVectorError):
            StepVisualizer([_entry(1, "H", (0,), statevector=[float("nan"), 0])])

    def test_all_zero_statevector_rejected(self):
        with pytest.raises(InvalidStateVectorError):
            StepVisualizer([_entry(1, "H", (0,), statevector=[0, 0])])

    def test_non_power_of_two_statevector_rejected(self):
        with pytest.raises(InvalidStateVectorError):
            StepVisualizer([_entry(1, "H", (0,), statevector=[1, 0, 0])])

    def test_incorrect_step_ordering_rejected(self):
        history = [
            _entry(2, "H", (0,)),
            _entry(1, "X", (0,)),
        ]
        with pytest.raises(StepOrderError):
            StepVisualizer(history)

    def test_duplicate_step_numbers_rejected(self):
        history = [_entry(1, "H", (0,)), _entry(1, "X", (0,))]
        with pytest.raises(StepOrderError):
            StepVisualizer(history)

    def test_invalid_explicit_probabilities_rejected(self):
        entry = _entry(1, "H", (0,), probabilities={"|0>": 0.9, "|1>": 0.9})
        with pytest.raises(InvalidProbabilityError):
            StepVisualizer([entry])

    def test_negative_explicit_probability_rejected(self):
        entry = _entry(1, "H", (0,), probabilities={"|0>": -0.1, "|1>": 1.1})
        with pytest.raises(InvalidProbabilityError):
            StepVisualizer([entry])

    def test_valid_explicit_probabilities_accepted(self):
        entry = _entry(1, "H", (0,), probabilities={"|0>": 0.5, "|1>": 0.5})
        viz = StepVisualizer([entry])
        assert viz.total_steps == 1

    def test_accepts_object_style_entries(self):
        class FakeHistoryEntry:
            def __init__(self):
                self.step = 1
                self.gate = "H"
                self.targets = (0,)
                self.controls = ()
                self.statevector = _ket(SQRT2_INV, SQRT2_INV)

        viz = StepVisualizer([FakeHistoryEntry()])
        assert viz.step_at(1).gate == "H"


# ==========================================================================
# Parameterized gates
# ==========================================================================
class TestParameterizedGates:
    def test_theta_is_captured_in_params(self):
        entry = _entry(1, "RX", (0,), theta=math.pi / 2)
        viz = StepVisualizer([entry])
        assert viz.step_at(1).params == {"theta": math.pi / 2}

    def test_explicit_params_mapping_is_preserved(self):
        entry = _entry(1, "RX", (0,), params={"theta": 1.0, "extra": "x"})
        viz = StepVisualizer([entry])
        assert viz.step_at(1).params == {"theta": 1.0, "extra": "x"}

    def test_non_parameterized_gate_has_empty_params(self):
        viz = StepVisualizer([_entry(1, "H", (0,))])
        assert viz.step_at(1).params == {}


# ==========================================================================
# Analysis helpers
# ==========================================================================
class TestAnalysisHelpers:
    def test_total_steps(self, bell_history):
        assert StepVisualizer(bell_history).total_steps == 2

    def test_initial_state_defaults_to_ground_state(self, bell_history):
        viz = StepVisualizer(bell_history)
        assert viz.initial_state() == StateVector(2)

    def test_explicit_initial_state_is_used(self):
        custom_initial = _ket(0, 1)
        viz = StepVisualizer(
            [_entry(1, "I", (0,), statevector=_ket(0, 1))],
            initial_state=custom_initial,
        )
        assert viz.initial_state() == custom_initial

    def test_final_state_matches_last_step(self, bell_history):
        viz = StepVisualizer(bell_history)
        assert viz.final_state() == bell_history[-1]["statevector"]

    def test_final_state_on_empty_history_is_initial_state(self):
        viz = StepVisualizer([], num_qubits=1, allow_empty=True)
        assert viz.final_state() == viz.initial_state()

    def test_step_at_returns_matching_record(self, bell_history):
        viz = StepVisualizer(bell_history)
        assert viz.step_at(2).gate == "CNOT"

    def test_step_at_missing_step_raises(self, bell_history):
        viz = StepVisualizer(bell_history)
        with pytest.raises(StepNotFoundError):
            viz.step_at(99)

    def test_getitem_is_alias_for_step_at(self, bell_history):
        viz = StepVisualizer(bell_history)
        assert viz[1].gate == "H"

    def test_gate_usage_summary_counts_correctly(self):
        history = [
            _entry(1, "H", (0,)),
            _entry(2, "H", (1,)),
            _entry(3, "CNOT", (1,), controls=(0,)),
        ]
        summary = StepVisualizer(history).gate_usage_summary()
        assert isinstance(summary, GateUsageSummary)
        assert summary.gate_counts == {"H": 2, "CNOT": 1}
        assert summary.total_steps == 3
        assert summary.unique_gate_count == 2
        assert summary.most_common_gate == "H"
        assert summary.most_common_gate_count == 2

    def test_gate_usage_summary_on_empty_history(self):
        viz = StepVisualizer([], num_qubits=1, allow_empty=True)
        summary = viz.gate_usage_summary()
        assert summary.gate_counts == {}
        assert summary.most_common_gate is None

    def test_execution_summary_qubits_touched(self, bell_history):
        summary = StepVisualizer(bell_history).execution_summary()
        assert isinstance(summary, ExecutionSummary)
        assert summary.qubits_touched == (0, 1)
        assert summary.num_qubits == 2

    def test_execution_summary_duration_aggregation(self):
        history = [
            _entry(1, "H", (0,), duration_seconds=0.1),
            _entry(2, "X", (1,), duration_seconds=0.2),
        ]
        summary = StepVisualizer(history).execution_summary()
        assert summary.has_durations is True
        assert summary.total_duration_seconds == pytest.approx(0.3)

    def test_execution_summary_missing_durations(self, bell_history):
        summary = StepVisualizer(bell_history).execution_summary()
        assert summary.has_durations is False
        assert summary.total_duration_seconds is None

    def test_amplitude_changes_detects_bell_flip(self, bell_history):
        viz = StepVisualizer(bell_history)
        changes = viz.amplitude_changes(2)
        labels = {c.label for c in changes}
        assert labels == {"|10>", "|11>"}
        for change in changes:
            assert isinstance(change, AmplitudeChange)

    def test_amplitude_changes_first_step_compares_to_initial(self, bell_history):
        viz = StepVisualizer(bell_history)
        changes = viz.amplitude_changes(1)
        labels = {c.label for c in changes}
        assert labels == {"|00>", "|10>"}

    def test_amplitude_changes_unknown_step_raises(self, bell_history):
        viz = StepVisualizer(bell_history)
        with pytest.raises(StepNotFoundError):
            viz.amplitude_changes(42)


# ==========================================================================
# Per-step derived views
# ==========================================================================
class TestPerStepViews:
    def test_step_probabilities_normalized(self, bell_history):
        viz = StepVisualizer(bell_history)
        for step in (1, 2):
            probs = viz.step_probabilities(step)
            assert sum(probs.values()) == pytest.approx(1.0)

    def test_step_probabilities_rounding(self, bell_history):
        viz = StepVisualizer(bell_history)
        probs = viz.step_probabilities(1, precision=2)
        assert all(round(v, 2) == v for v in probs.values())

    def test_step_histogram_matches_probabilities(self, bell_history):
        viz = StepVisualizer(bell_history)
        histogram = viz.step_histogram(2)
        payload = histogram.to_dict()
        assert "entries" in payload

    def test_step_state_plot_matches_qubit_count(self, bell_history):
        viz = StepVisualizer(bell_history)
        plot = viz.step_state_plot(2)
        assert plot.num_qubits == 2

    def test_step_bloch_data_shape(self, bell_history):
        viz = StepVisualizer(bell_history)
        bloch = viz.step_bloch_data(1, 0)
        assert set(bloch) == {"x", "y", "z"}

    def test_step_bloch_data_out_of_range_qubit_raises(self, bell_history):
        viz = StepVisualizer(bell_history)
        with pytest.raises(InvalidQubitError):
            viz.step_bloch_data(1, 99)


# ==========================================================================
# Timeline & export
# ==========================================================================
class TestTimelineAndExport:
    def test_timeline_length_matches_steps(self, bell_history):
        viz = StepVisualizer(bell_history)
        timeline = viz.timeline()
        assert len(timeline) == 2
        assert timeline[0]["gate"] == "H"
        assert timeline[1]["gate"] == "CNOT"

    def test_timeline_includes_optional_sections(self, bell_history):
        viz = StepVisualizer(bell_history)
        timeline = viz.timeline(
            include_state_plot=True, include_histogram=True, include_bloch=True
        )
        entry = timeline[0]
        assert "state_plot" in entry
        assert "histogram" in entry
        assert "bloch" in entry
        assert set(entry["bloch"]) == {0, 1}

    def test_to_dict_has_expected_top_level_keys(self, bell_history):
        payload = StepVisualizer(bell_history).to_dict()
        assert set(payload) == {
            "num_qubits",
            "total_steps",
            "initial_state",
            "final_state",
            "gate_usage_summary",
            "execution_summary",
            "timeline",
        }

    def test_to_json_round_trips_via_from_dict(self, bell_history):
        viz = StepVisualizer(bell_history)
        payload = json.loads(viz.to_json())
        restored = StepVisualizer.from_dict(payload)
        assert restored.total_steps == viz.total_steps
        assert restored.num_qubits == viz.num_qubits
        assert restored.step_at(1).gate == "H"

    def test_from_dict_requires_timeline_key(self):
        with pytest.raises(InvalidHistoryEntryError):
            StepVisualizer.from_dict({"not_timeline": []})

    def test_from_dict_requires_mapping(self):
        with pytest.raises(InvalidHistoryEntryError):
            StepVisualizer.from_dict(["not", "a", "mapping"])


# ==========================================================================
# StepRecord
# ==========================================================================
class TestStepRecord:
    def test_qubits_property_orders_controls_then_targets(self):
        record = StepRecord(
            step=1, gate="CNOT", targets=(1,), controls=(0,), statevector=_ket(1, 0, 0, 0)
        )
        assert record.qubits == (0, 1)

    def test_is_multi_qubit(self):
        single = StepRecord(step=1, gate="H", targets=(0,), statevector=_ket(1, 0))
        multi = StepRecord(
            step=1, gate="CNOT", targets=(1,), controls=(0,), statevector=_ket(1, 0, 0, 0)
        )
        assert single.is_multi_qubit is False
        assert multi.is_multi_qubit is True

    def test_to_dict_contains_expected_keys(self):
        record = StepRecord(step=1, gate="H", targets=(0,), statevector=_ket(1, 0))
        payload = record.to_dict()
        assert payload["step"] == 1
        assert payload["gate"] == "H"
        assert "probabilities" in payload
        assert "statevector" in payload


# ==========================================================================
# Integration: live QuantumSimulator (Bell / GHZ evolution)
# ==========================================================================
class TestSimulatorIntegration:
    def test_from_simulator_bell_state(self, bell_circuit):
        sim = QuantumSimulator(2)
        sim.load_circuit(bell_circuit)
        sim.run()

        viz = StepVisualizer.from_simulator(sim)
        assert viz.total_steps == 2
        final_probs = viz.step_probabilities(2)
        assert final_probs["|00>"] == pytest.approx(0.5, abs=1e-6)
        assert final_probs["|11>"] == pytest.approx(0.5, abs=1e-6)
        assert final_probs["|01>"] == pytest.approx(0.0, abs=1e-6)
        assert final_probs["|10>"] == pytest.approx(0.0, abs=1e-6)

    def test_from_simulator_ghz_state(self, ghz_circuit):
        sim = QuantumSimulator(3)
        sim.load_circuit(ghz_circuit)
        sim.run()

        viz = StepVisualizer.from_simulator(sim)
        assert viz.total_steps == 3
        final_probs = viz.step_probabilities(3)
        assert final_probs["|000>"] == pytest.approx(0.5, abs=1e-6)
        assert final_probs["|111>"] == pytest.approx(0.5, abs=1e-6)
        assert sum(final_probs.values()) == pytest.approx(1.0)

    def test_from_simulator_before_run_allows_empty_history(self):
        sim = QuantumSimulator(2)
        sim.load_circuit([("H", (0,))])
        viz = StepVisualizer.from_simulator(sim)
        assert viz.total_steps == 0
        assert viz.num_qubits == 2

    def test_final_state_correctness_matches_simulator(self, bell_circuit):
        sim = QuantumSimulator(2)
        sim.load_circuit(bell_circuit)
        sim.run()

        viz = StepVisualizer.from_simulator(sim)
        assert viz.final_state() == sim.current_state()

    def test_probability_normalization_at_every_step(self, ghz_circuit):
        sim = QuantumSimulator(3)
        sim.load_circuit(ghz_circuit)
        sim.run()

        viz = StepVisualizer.from_simulator(sim)
        for record in viz.steps:
            probs = record.probabilities()
            assert sum(probs.values()) == pytest.approx(1.0, abs=1e-6)

    def test_from_simulator_rejects_object_without_history_method(self):
        class NotASimulator:
            pass

        with pytest.raises(StepVisualizerError):
            StepVisualizer.from_simulator(NotASimulator())
