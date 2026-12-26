"""
test_statevector.py

Unit tests for the StateVector class in simulator/statevector.py.
"""

import unittest
import numpy as np
from simulator.qubit import Qubit
from simulator.statevector import StateVector

class TestStateVectorInitialization(unittest.TestCase):
    def test_single_qubit_ground_state(self):
        state = StateVector(1)
        np.testing.assert_allclose(state.amplitudes, [1, 0])

    def test_two_qubit_ground_state(self):
        state = StateVector(2)
        expected = np.zeros(4, dtype=complex)
        expected[0] = 1
        np.testing.assert_allclose(state.amplitudes, expected)

    def test_three_qubit_dimension_is_eight(self):
        state = StateVector(3)
        self.assertEqual(state.dimension, 8)
        self.assertEqual(state.num_qubits, 3)

    def test_rejects_zero_qubits(self):
        with self.assertRaises(ValueError):
            StateVector(0)

    def test_rejects_negative_qubits(self):
        with self.assertRaises(ValueError):
            StateVector(-2)

class TestStateVectorFromQubits(unittest.TestCase):
    def test_two_independent_qubits_combine_correctly(self):
        state = StateVector.from_qubits([Qubit.one(), Qubit.zero()])
        # |1> (x) |0> = |10> -> index 2
        np.testing.assert_allclose(state.amplitudes, [0, 0, 1, 0])

    def test_three_qubit_combination(self):
        qubits = [Qubit.one(), Qubit.zero(), Qubit.one()]
        state = StateVector.from_qubits(qubits)
        # |101> -> binary 101 = index 5
        expected = np.zeros(8, dtype=complex)
        expected[5] = 1
        np.testing.assert_allclose(state.amplitudes, expected)

    def test_rejects_empty_qubit_list(self):
        with self.assertRaises(ValueError):
            StateVector.from_qubits([])

class TestStateVectorFromAmplitudes(unittest.TestCase):
    def test_normalizes_raw_amplitudes(self):
        state = StateVector.from_amplitudes([1, 1, 1, 1])
        self.assertTrue(state.is_normalized())

    def test_infers_correct_qubit_count(self):
        state = StateVector.from_amplitudes(np.ones(8))
        self.assertEqual(state.num_qubits, 3)

    def test_rejects_non_power_of_two_length(self):
        with self.assertRaises(ValueError):
            StateVector.from_amplitudes([1, 1, 1])

class TestStateVectorBehavior(unittest.TestCase):
    def test_probabilities_sum_to_one(self):
        state = StateVector.from_amplitudes([1, 1, 1, 1])
        self.assertAlmostEqual(np.sum(state.probabilities()), 1.0)

    def test_uniform_superposition_probabilities(self):
        state = StateVector.from_amplitudes(np.ones(8))
        probabilities = state.probabilities()
        for probability in probabilities:
            self.assertAlmostEqual(probability, 1 / 8)

    def test_ket_notation_for_ground_state(self):
        self.assertIn("|00>", StateVector(2).to_ket_notation())

    def test_manual_normalize_fixes_unnormalized_amplitudes(self):
        state = StateVector(1)
        state._amplitudes = np.array([2, 0], dtype=complex)  # force unnormalized
        self.assertFalse(state.is_normalized())
        state.normalize()
        self.assertTrue(state.is_normalized())

    def test_amplitudes_property_returns_copy(self):
        state = StateVector(1)
        amplitudes = state.amplitudes
        amplitudes[0] = 999
        np.testing.assert_allclose(state.amplitudes, [1, 0])  # unaffected

if __name__ == "__main__":
    unittest.main()
