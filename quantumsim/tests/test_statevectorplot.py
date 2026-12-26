"""
test_statevectorplot.py

Unit tests for the StateVectorPlot class in simulator/statevectorplot.py.
"""

import math
import unittest

import numpy as np

from simulator.simulator import QuantumSimulator
from simulator.statevector import StateVector
from simulator.Visualization.statevectorplot import (
    AmplitudeEntry,
    EmptyStateVectorError,
    InvalidAmplitudeError,
    InvalidDimensionError,
    InvalidSelectionError,
    LabelMismatchError,
    NonNormalizedStateError,
    StateVectorPlot,
    StateVectorPlotError,
)

SQRT2_INV = 1 / math.sqrt(2)


class TestStateVectorPlotConstruction(unittest.TestCase):
    def test_builds_from_ket_zero(self):
        plot = StateVectorPlot([1, 0])
        self.assertEqual(plot.dimension, 2)
        self.assertEqual(plot.num_qubits, 1)

    def test_builds_from_ket_one(self):
        plot = StateVectorPlot([0, 1])
        self.assertEqual(plot.most_probable_state(), ("|1>", 1.0))

    def test_default_labels_are_ket_notation(self):
        plot = StateVectorPlot([SQRT2_INV, SQRT2_INV])
        self.assertEqual(plot.labels, ("|0>", "|1>"))

    def test_custom_labels_are_preserved(self):
        plot = StateVectorPlot([1, 0], ["ground", "excited"])
        self.assertEqual(plot.labels, ("ground", "excited"))

    def test_bell_state_labels_and_dimension(self):
        plot = StateVectorPlot([SQRT2_INV, 0, 0, SQRT2_INV])
        self.assertEqual(plot.labels, ("|00>", "|01>", "|10>", "|11>"))
        self.assertEqual(plot.num_qubits, 2)

    def test_ghz_state_supported(self):
        amp = 1 / math.sqrt(2)
        plot = StateVectorPlot([amp, 0, 0, 0, 0, 0, 0, amp])
        self.assertEqual(plot.num_qubits, 3)
        self.assertAlmostEqual(plot.probability_sum(), 1.0)

    def test_rejects_none(self):
        with self.assertRaises(InvalidAmplitudeError):
            StateVectorPlot(None)

    def test_rejects_empty_vector(self):
        with self.assertRaises(EmptyStateVectorError):
            StateVectorPlot([])

    def test_rejects_non_power_of_two_length(self):
        with self.assertRaises(InvalidDimensionError):
            StateVectorPlot([1, 0, 0])

    def test_rejects_non_normalized_vector(self):
        with self.assertRaises(NonNormalizedStateError):
            StateVectorPlot([1, 1])

    def test_rejects_nan_amplitude(self):
        with self.assertRaises(InvalidAmplitudeError):
            StateVectorPlot([float("nan"), 0])

    def test_rejects_infinite_amplitude(self):
        with self.assertRaises(InvalidAmplitudeError):
            StateVectorPlot([float("inf"), 0])

    def test_rejects_unsupported_input_type(self):
        with self.assertRaises(InvalidAmplitudeError):
            StateVectorPlot({"0": 1, "1": 0})

    def test_rejects_non_numeric_values(self):
        with self.assertRaises(InvalidAmplitudeError):
            StateVectorPlot(["a", "b"])

    def test_rejects_mismatched_label_length(self):
        with self.assertRaises(LabelMismatchError):
            StateVectorPlot([1, 0], ["only_one"])

    def test_rejects_empty_string_label(self):
        with self.assertRaises(LabelMismatchError):
            StateVectorPlot([1, 0], ["ok", ""])

    def test_rejects_non_string_label(self):
        with self.assertRaises(LabelMismatchError):
            StateVectorPlot([1, 0], ["ok", 123])

    def test_rejects_negative_precision(self):
        with self.assertRaises(ValueError):
            StateVectorPlot([1, 0], precision=-1)

    def test_accepts_complex_amplitudes(self):
        plot = StateVectorPlot([SQRT2_INV, SQRT2_INV * 1j])
        entry = plot.entry_at(1)
        self.assertAlmostEqual(entry.imaginary, round(SQRT2_INV, plot.precision))


class TestStateVectorPlotFromStateVector(unittest.TestCase):
    def test_from_statevector_matches_amplitudes(self):
        state = StateVector.from_amplitudes([1, 0, 0, 1])
        plot = StateVectorPlot.from_statevector(state)
        np.testing.assert_allclose(plot.amplitudes, state.amplitudes)

    def test_from_statevector_rejects_non_statevector(self):
        with self.assertRaises(TypeError):
            StateVectorPlot.from_statevector([1, 0])

    def test_from_amplitudes_equivalent_to_constructor(self):
        a = StateVectorPlot.from_amplitudes([1, 0])
        b = StateVectorPlot([1, 0])
        self.assertEqual(a, b)


class TestStateVectorPlotEntries(unittest.TestCase):
    def setUp(self):
        # |00> with amplitude 0.6, |11> with amplitude 0.8 (already normalized)
        self.plot = StateVectorPlot([0.6, 0, 0, 0.8])

    def test_unsorted_entries_preserve_original_order(self):
        entries = self.plot.entries()
        self.assertEqual([e.index for e in entries], [0, 1, 2, 3])

    def test_sorted_entries_are_descending_by_probability(self):
        entries = self.plot.entries(sort=True)
        probs = [e.probability for e in entries]
        self.assertEqual(probs, sorted(probs, reverse=True))

    def test_top_n_limits_result_size(self):
        entries = self.plot.entries(top_n=1)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0].label, "|11>")

    def test_filter_zero_removes_zero_amplitude_states(self):
        entries = self.plot.entries(filter_zero=True)
        self.assertEqual(len(entries), 2)
        self.assertTrue(all(e.magnitude > 0 for e in entries))

    def test_precision_rounds_values(self):
        plot = StateVectorPlot([SQRT2_INV, SQRT2_INV])
        entries = plot.entries(precision=2)
        self.assertEqual(entries[0].magnitude, 0.71)

    def test_rejects_zero_top_n(self):
        with self.assertRaises(InvalidSelectionError):
            self.plot.entries(top_n=0)

    def test_rejects_top_n_exceeding_state_count(self):
        with self.assertRaises(InvalidSelectionError):
            self.plot.entries(top_n=99)

    def test_entry_at_returns_correct_entry(self):
        entry = self.plot.entry_at(3)
        self.assertIsInstance(entry, AmplitudeEntry)
        self.assertEqual(entry.magnitude, 0.8)

    def test_entry_at_rejects_out_of_range_index(self):
        with self.assertRaises(InvalidSelectionError):
            self.plot.entry_at(99)

    def test_probability_matches_magnitude_squared(self):
        for entry in self.plot.entries():
            self.assertAlmostEqual(entry.probability, round(entry.magnitude ** 2, 6))


class TestStateVectorPlotPhase(unittest.TestCase):
    def test_real_positive_amplitude_has_zero_phase(self):
        plot = StateVectorPlot([1, 0])
        self.assertEqual(plot.entry_at(0).phase_radians, 0.0)

    def test_imaginary_amplitude_has_quarter_turn_phase(self):
        plot = StateVectorPlot([0, 1j])
        entry = plot.entry_at(1)
        self.assertAlmostEqual(entry.phase_radians, math.pi / 2, places=6)
        self.assertAlmostEqual(entry.phase_degrees, 90.0, places=6)

    def test_negative_real_amplitude_has_pi_phase(self):
        plot = StateVectorPlot([-1, 0])
        self.assertAlmostEqual(plot.entry_at(0).phase_radians, math.pi, places=6)

    def test_zero_amplitude_has_zero_phase_by_convention(self):
        plot = StateVectorPlot([1, 0])
        self.assertEqual(plot.entry_at(1).phase_radians, 0.0)


class TestStateVectorPlotStatistics(unittest.TestCase):
    def test_uniform_state_statistics(self):
        plot = StateVectorPlot([0.5, 0.5, 0.5, 0.5])
        stats = plot.statistics()
        self.assertAlmostEqual(stats.probability_sum, 1.0)
        self.assertAlmostEqual(stats.average_probability, 0.25)
        self.assertEqual(stats.nonzero_count, 4)

    def test_max_and_min_amplitude(self):
        plot = StateVectorPlot([0.6, 0, 0, 0.8])
        self.assertEqual(plot.max_amplitude(), ("|11>", 0.8))
        self.assertEqual(plot.min_amplitude(), ("|01>", 0.0))

    def test_most_probable_state(self):
        plot = StateVectorPlot([0.6, 0, 0, 0.8])
        label, probability = plot.most_probable_state()
        self.assertEqual(label, "|11>")
        self.assertAlmostEqual(probability, 0.64)

    def test_global_phase_of_real_positive_dominant_amplitude(self):
        plot = StateVectorPlot([0.6, 0, 0, 0.8])
        self.assertEqual(plot.global_phase(), 0.0)

    def test_global_phase_degrees(self):
        plot = StateVectorPlot([0, 1j])
        self.assertAlmostEqual(plot.global_phase(degrees=True), 90.0)

    def test_statistics_reflect_full_state_regardless_of_view(self):
        plot = StateVectorPlot([0.6, 0, 0, 0.8])
        _ = plot.entries(top_n=1)  # exercising a view must not mutate stats
        self.assertEqual(plot.statistics().dimension, 4)


class TestStateVectorPlotFidelity(unittest.TestCase):
    def test_fidelity_with_self_is_one(self):
        plot = StateVectorPlot([SQRT2_INV, SQRT2_INV])
        self.assertAlmostEqual(plot.fidelity_with(plot), 1.0)

    def test_fidelity_with_orthogonal_state_is_zero(self):
        a = StateVectorPlot([1, 0])
        b = StateVectorPlot([0, 1])
        self.assertAlmostEqual(a.fidelity_with(b), 0.0)

    def test_fidelity_rejects_non_plot(self):
        plot = StateVectorPlot([1, 0])
        with self.assertRaises(TypeError):
            plot.fidelity_with([1, 0])

    def test_fidelity_rejects_dimension_mismatch(self):
        a = StateVectorPlot([1, 0])
        b = StateVectorPlot([SQRT2_INV, 0, 0, SQRT2_INV])
        with self.assertRaises(ValueError):
            a.fidelity_with(b)


class TestStateVectorPlotExport(unittest.TestCase):
    def setUp(self):
        self.plot = StateVectorPlot([SQRT2_INV, SQRT2_INV], ["heads", "tails"])

    def test_to_dict_contains_expected_keys(self):
        payload = self.plot.to_dict()
        expected = {
            "labels", "real", "imaginary", "magnitude", "probability",
            "phase_radians", "phase_degrees", "entries", "statistics", "metadata",
        }
        self.assertEqual(set(payload.keys()), expected)

    def test_to_dict_arrays_are_json_serializable(self):
        import json
        json.dumps(self.plot.to_dict())  # must not raise

    def test_to_json_round_trips_through_from_dict_real_imaginary(self):
        import json

        payload = json.loads(self.plot.to_json())
        rebuilt = StateVectorPlot.from_dict(payload)
        self.assertEqual(rebuilt.labels, self.plot.labels)
        np.testing.assert_allclose(rebuilt.amplitudes, self.plot.amplitudes, atol=1e-6)

    def test_from_dict_supports_magnitude_phase_shape(self):
        payload = {
            "magnitude": [e.magnitude for e in self.plot.entries()],
            "phase_radians": [e.phase_radians for e in self.plot.entries()],
            "labels": list(self.plot.labels),
        }
        rebuilt = StateVectorPlot.from_dict(payload)
        self.assertEqual(rebuilt.labels, self.plot.labels)

    def test_from_dict_supports_entries_shape(self):
        payload = {"entries": [e.to_dict() for e in self.plot.entries()]}
        rebuilt = StateVectorPlot.from_dict(payload)
        self.assertEqual(rebuilt.labels, self.plot.labels)

    def test_from_dict_rejects_unrecognized_shape(self):
        with self.assertRaises(StateVectorPlotError):
            StateVectorPlot.from_dict({"unexpected": True})


class TestStateVectorPlotLargeState(unittest.TestCase):
    """Covers the project's stated maximum: 4 qubits (dimension 16).

    ``StateVector.__init__`` hard-caps registers at 4 qubits
    (``QSimulon currently supports a maximum of 4 qubits``), so 16
    amplitudes is the largest state this module will ever actually see
    in this project -- these tests exercise exactly that boundary
    rather than an arbitrary larger size.
    """

    def _uniform_16_state(self) -> StateVectorPlot:
        amplitude = 1 / math.sqrt(16)
        return StateVectorPlot([amplitude] * 16)

    def test_builds_4_qubit_state(self):
        plot = self._uniform_16_state()
        self.assertEqual(plot.num_qubits, 4)
        self.assertEqual(plot.dimension, 16)

    def test_labels_cover_all_16_basis_states(self):
        plot = self._uniform_16_state()
        self.assertEqual(len(set(plot.labels)), 16)
        self.assertEqual(plot.labels[0], "|0000>")
        self.assertEqual(plot.labels[-1], "|1111>")

    def test_probability_sum_is_one_for_16_states(self):
        plot = self._uniform_16_state()
        self.assertAlmostEqual(plot.probability_sum(), 1.0)
        self.assertAlmostEqual(plot.average_probability(), 1 / 16)

    def test_to_json_from_dict_round_trip_for_16_states(self):
        import json

        # A non-uniform 4-qubit state (single-excitation-style: two
        # nonzero amplitudes, one with a nontrivial phase) so the
        # round trip also exercises phase reconstruction, not just
        # magnitude.
        amplitudes = [0.0] * 16
        amplitudes[0] = SQRT2_INV
        amplitudes[15] = SQRT2_INV * 1j
        plot = StateVectorPlot(amplitudes)

        payload = json.loads(plot.to_json())
        self.assertEqual(len(payload["labels"]), 16)

        rebuilt = StateVectorPlot.from_dict(payload)
        self.assertEqual(rebuilt.labels, plot.labels)
        np.testing.assert_allclose(rebuilt.amplitudes, plot.amplitudes, atol=1e-6)
        self.assertEqual(rebuilt.dimension, 16)

    def test_top_n_on_16_state_distribution(self):
        plot = self._uniform_16_state()
        entries = plot.entries(top_n=5)
        self.assertEqual(len(entries), 5)


class TestStateVectorPlotPrecisionEdgeCases(unittest.TestCase):
    def test_zero_precision_rounds_to_whole_numbers(self):
        plot = StateVectorPlot([1, 0], precision=0)
        entry = plot.entry_at(0)
        self.assertEqual(entry.magnitude, 1.0)
        self.assertEqual(entry.real, 1.0)

    def test_zero_precision_via_entries_override(self):
        plot = StateVectorPlot([SQRT2_INV, SQRT2_INV])
        entries = plot.entries(precision=0)
        self.assertEqual(entries[0].magnitude, 1.0)

    def test_high_precision_preserves_more_digits(self):
        plot = StateVectorPlot([SQRT2_INV, SQRT2_INV], precision=12)
        entry = plot.entry_at(0)
        self.assertAlmostEqual(entry.magnitude, SQRT2_INV, places=10)

    def test_rejects_negative_precision_override_in_entries(self):
        plot = StateVectorPlot([1, 0])
        with self.assertRaises(ValueError):
            plot.entries(precision=-1)


class TestQuantumSimulatorStatePlotIntegration(unittest.TestCase):
    def test_state_plot_reflects_current_state(self):
        sim = QuantumSimulator(2)
        sim._state = StateVector.from_amplitudes([1, 0, 0, 1])  # Bell-like state
        plot = sim.state_plot()
        self.assertIsInstance(plot, StateVectorPlot)
        np.testing.assert_allclose(sorted(plot.probabilities()), [0.0, 0.0, 0.5, 0.5])

    def test_state_plot_precision_is_configurable(self):
        sim = QuantumSimulator(1)
        sim._state = StateVector.from_amplitudes([1, 1])
        plot = sim.state_plot(precision=2)
        self.assertEqual(plot.precision, 2)

    def test_state_plot_and_histogram_agree_on_probabilities(self):
        sim = QuantumSimulator(2)
        sim._state = StateVector.from_amplitudes([1, 0, 0, 1])
        plot = sim.state_plot()
        hist = sim.histogram()
        np.testing.assert_allclose(sorted(plot.probabilities()), sorted(hist.probabilities))


class TestStateVectorPlotDunderMethods(unittest.TestCase):
    def test_len_returns_dimension(self):
        plot = StateVectorPlot([1, 0])
        self.assertEqual(len(plot), 2)

    def test_iter_yields_entries(self):
        plot = StateVectorPlot([1, 0])
        self.assertEqual(len(list(plot)), 2)

    def test_equality_compares_labels_and_amplitudes(self):
        a = StateVectorPlot([1, 0])
        b = StateVectorPlot([1, 0])
        c = StateVectorPlot([0, 1])
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)


if __name__ == "__main__":
    unittest.main()
