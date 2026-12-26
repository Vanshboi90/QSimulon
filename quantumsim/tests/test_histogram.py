"""
test_histogram.py

Unit tests for the Histogram class in simulator/histogram.py.
"""

import unittest

import numpy as np

from simulator.Visualization.histogram import (
    EmptyDistributionError,
    Histogram,
    HistogramEntry,
    InvalidProbabilityError,
    InvalidSelectionError,
    LabelMismatchError,
)
from simulator.simulator import QuantumSimulator
from simulator.statevector import StateVector


class TestHistogramConstruction(unittest.TestCase):
    def test_builds_from_valid_probabilities(self):
        hist = Histogram([0.5, 0.5])
        self.assertEqual(hist.num_states, 2)

    def test_default_labels_are_ket_notation_for_power_of_two(self):
        hist = Histogram([0.25, 0.25, 0.25, 0.25])
        self.assertEqual(hist.labels, ("|00>", "|01>", "|10>", "|11>"))

    def test_default_labels_fall_back_for_non_power_of_two(self):
        hist = Histogram([0.2, 0.3, 0.5])
        self.assertEqual(hist.labels, ("state_0", "state_1", "state_2"))

    def test_custom_labels_are_preserved(self):
        hist = Histogram([0.5, 0.5], ["heads", "tails"])
        self.assertEqual(hist.labels, ("heads", "tails"))

    def test_rejects_none_probabilities(self):
        with self.assertRaises(InvalidProbabilityError):
            Histogram(None)

    def test_rejects_empty_probabilities(self):
        with self.assertRaises(EmptyDistributionError):
            Histogram([])

    def test_rejects_negative_probabilities(self):
        with self.assertRaises(InvalidProbabilityError):
            Histogram([1.5, -0.5])

    def test_rejects_nan_probabilities(self):
        with self.assertRaises(InvalidProbabilityError):
            Histogram([float("nan"), 1.0])

    def test_rejects_non_normalized_vector(self):
        with self.assertRaises(InvalidProbabilityError):
            Histogram([0.1, 0.1])

    def test_rejects_non_numeric_probabilities(self):
        with self.assertRaises(InvalidProbabilityError):
            Histogram(["a", "b"])

    def test_rejects_mismatched_label_length(self):
        with self.assertRaises(LabelMismatchError):
            Histogram([0.5, 0.5], ["only_one"])

    def test_rejects_empty_string_label(self):
        with self.assertRaises(LabelMismatchError):
            Histogram([0.5, 0.5], ["ok", ""])

    def test_rejects_non_string_label(self):
        with self.assertRaises(LabelMismatchError):
            Histogram([0.5, 0.5], ["ok", 123])

    def test_rejects_negative_precision(self):
        with self.assertRaises(ValueError):
            Histogram([0.5, 0.5], precision=-1)


class TestHistogramFromStateVector(unittest.TestCase):
    def test_from_statevector_matches_probabilities(self):
        state = StateVector.from_amplitudes([1, 0, 0, 1])
        hist = Histogram.from_statevector(state)
        np.testing.assert_allclose(sorted(hist.probabilities), [0.0, 0.0, 0.5, 0.5])

    def test_from_statevector_rejects_non_statevector(self):
        with self.assertRaises(TypeError):
            Histogram.from_statevector([0.5, 0.5])


class TestHistogramFromProbabilityDict(unittest.TestCase):
    def test_from_probability_dict_preserves_labels(self):
        hist = Histogram.from_probability_dict({"|0>": 0.5, "|1>": 0.5})
        self.assertEqual(hist.labels, ("|0>", "|1>"))

    def test_from_probability_dict_rejects_none(self):
        with self.assertRaises(InvalidProbabilityError):
            Histogram.from_probability_dict(None)


class TestHistogramEntries(unittest.TestCase):
    def setUp(self):
        self.hist = Histogram([0.1, 0.6, 0.0, 0.3])

    def test_unsorted_entries_preserve_original_order(self):
        entries = self.hist.entries()
        self.assertEqual([e.index for e in entries], [0, 1, 2, 3])

    def test_sorted_entries_are_descending(self):
        entries = self.hist.entries(sort=True)
        probs = [e.probability for e in entries]
        self.assertEqual(probs, sorted(probs, reverse=True))

    def test_top_n_limits_result_size(self):
        entries = self.hist.entries(top_n=2)
        self.assertEqual(len(entries), 2)
        self.assertEqual(entries[0].probability, 0.6)

    def test_top_n_implies_sort(self):
        entries = self.hist.entries(top_n=1)
        self.assertEqual(entries[0].label, "|01>")

    def test_filter_zero_removes_zero_states(self):
        entries = self.hist.entries(filter_zero=True)
        self.assertTrue(all(e.probability > 0 for e in entries))
        self.assertEqual(len(entries), 3)

    def test_precision_rounds_probabilities(self):
        hist = Histogram([1 / 3, 2 / 3])
        entries = hist.entries(precision=2)
        self.assertEqual(entries[0].probability, 0.33)

    def test_rejects_zero_top_n(self):
        with self.assertRaises(InvalidSelectionError):
            self.hist.entries(top_n=0)

    def test_rejects_top_n_exceeding_state_count(self):
        with self.assertRaises(InvalidSelectionError):
            self.hist.entries(top_n=99)

    def test_rejects_non_int_top_n(self):
        with self.assertRaises(InvalidSelectionError):
            self.hist.entries(top_n=1.5)

    def test_entry_at_returns_correct_entry(self):
        entry = self.hist.entry_at(1)
        self.assertIsInstance(entry, HistogramEntry)
        self.assertEqual(entry.probability, 0.6)

    def test_entry_at_rejects_out_of_range_index(self):
        with self.assertRaises(InvalidSelectionError):
            self.hist.entry_at(99)


class TestHistogramStatistics(unittest.TestCase):
    def test_uniform_distribution_statistics(self):
        hist = Histogram([0.25, 0.25, 0.25, 0.25])
        stats = hist.statistics()
        self.assertAlmostEqual(stats.mean_probability, 0.25)
        self.assertAlmostEqual(stats.std_probability, 0.0)
        self.assertAlmostEqual(stats.entropy_bits, 2.0)
        self.assertEqual(stats.nonzero_count, 4)

    def test_deterministic_distribution_has_zero_entropy(self):
        hist = Histogram([1.0, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(hist.entropy(), 0.0)
        self.assertEqual(hist.nonzero_count(), 1)

    def test_most_and_least_probable_state(self):
        hist = Histogram([0.1, 0.7, 0.2])
        self.assertEqual(hist.most_probable_state(), ("state_1", 0.7))
        self.assertEqual(hist.least_probable_state(), ("state_0", 0.1))

    def test_statistics_reflect_full_distribution_regardless_of_view(self):
        hist = Histogram([0.1, 0.6, 0.0, 0.3])
        _ = hist.entries(top_n=1)  # exercising a view must not mutate stats
        self.assertEqual(hist.statistics().total_states, 4)


class TestHistogramExport(unittest.TestCase):
    def setUp(self):
        self.hist = Histogram([0.5, 0.5], ["heads", "tails"])

    def test_to_dict_contains_expected_keys(self):
        payload = self.hist.to_dict()
        self.assertEqual(
            set(payload.keys()), {"labels", "probabilities", "entries", "statistics", "metadata"}
        )

    def test_to_json_round_trips_through_from_dict(self):
        import json

        payload = json.loads(self.hist.to_json())
        rebuilt = Histogram.from_dict(payload)
        self.assertEqual(rebuilt.labels, self.hist.labels)
        np.testing.assert_allclose(rebuilt.probabilities, self.hist.probabilities)

    def test_from_dict_supports_entries_shape(self):
        payload = {"entries": [e.to_dict() for e in self.hist.entries()]}
        rebuilt = Histogram.from_dict(payload)
        self.assertEqual(rebuilt.labels, self.hist.labels)

    def test_from_dict_rejects_unrecognized_shape(self):
        from simulator.Visualization.histogram import HistogramError

        with self.assertRaises(HistogramError):
            Histogram.from_dict({"unexpected": True})


class TestQuantumSimulatorHistogramIntegration(unittest.TestCase):
    def test_histogram_reflects_current_state(self):
        sim = QuantumSimulator(2)
        sim._state = StateVector.from_amplitudes([1, 0, 0, 1])  # Bell-like state
        hist = sim.histogram()
        self.assertIsInstance(hist, Histogram)
        np.testing.assert_allclose(sorted(hist.probabilities), [0.0, 0.0, 0.5, 0.5])

    def test_histogram_precision_is_configurable(self):
        sim = QuantumSimulator(1)
        sim._state = StateVector.from_amplitudes([1, 1])
        hist = sim.histogram(precision=2)
        self.assertEqual(hist.precision, 2)


class TestHistogramDunderMethods(unittest.TestCase):
    def test_len_returns_num_states(self):
        hist = Histogram([0.5, 0.5])
        self.assertEqual(len(hist), 2)

    def test_iter_yields_entries(self):
        hist = Histogram([0.5, 0.5])
        self.assertEqual(len(list(hist)), 2)

    def test_equality_compares_labels_and_probabilities(self):
        a = Histogram([0.5, 0.5])
        b = Histogram([0.5, 0.5])
        c = Histogram([0.9, 0.1])
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)


if __name__ == "__main__":
    unittest.main()
