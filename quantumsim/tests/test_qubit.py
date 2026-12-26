"""
test_qubit.py

Unit tests for the Qubit class in simulator/qubit.py.
"""
import unittest
import numpy as np
from simulator.qubit import Qubit

class TestQubitInitialization(unittest.TestCase):
    def test_default_is_zero_state(self):
        qubit = Qubit()
        np.testing.assert_allclose(qubit.state_vector, [1, 0])

    def test_zero_factory(self):
        qubit = Qubit.zero()
        np.testing.assert_allclose(qubit.state_vector, [1, 0])

    def test_one_factory(self):
        qubit = Qubit.one()
        np.testing.assert_allclose(qubit.state_vector, [0, 1])

    def test_unnormalized_input_is_auto_normalized(self):
        qubit = Qubit(alpha=1, beta=1)
        self.assertTrue(qubit.is_normalized())
        expected = 1 / np.sqrt(2)
        np.testing.assert_allclose(qubit.state_vector, [expected, expected])

    def test_complex_amplitudes_supported(self):
        qubit = Qubit(alpha=1j, beta=0)
        self.assertTrue(qubit.is_normalized())
        np.testing.assert_allclose(qubit.state_vector, [1j, 0])

class TestQubitValidation(unittest.TestCase):
    def test_rejects_non_numeric_amplitude(self):
        with self.assertRaises(TypeError):
            Qubit(alpha="not a number", beta=0)

    def test_rejects_both_zero_amplitudes(self):
        with self.assertRaises(ValueError):
            Qubit(alpha=0, beta=0)

    def test_rejects_nan_amplitude(self):
        with self.assertRaises(ValueError):
            Qubit(alpha=float("nan"), beta=0)

    def test_rejects_infinite_amplitude(self):
        with self.assertRaises(ValueError):
            Qubit(alpha=float("inf"), beta=0)

class TestQubitBehavior(unittest.TestCase):
    def test_probabilities_sum_to_one(self):
        qubit = Qubit(alpha=1, beta=1)
        self.assertAlmostEqual(np.sum(qubit.probabilities()), 1.0)

    def test_ket_notation_contains_expected_term(self):
        self.assertIn("|1>", Qubit.one().to_ket_notation())

    def test_manual_renormalize_is_idempotent(self):
        qubit = Qubit.zero()
        qubit.normalize()
        np.testing.assert_allclose(qubit.state_vector, [1, 0])

    def test_equality_between_equivalent_qubits(self):
        self.assertEqual(Qubit.zero(), Qubit(alpha=1, beta=0))

    def test_inequality_between_different_qubits(self):
        self.assertNotEqual(Qubit.zero(), Qubit.one())

    def test_state_vector_is_a_copy(self):
        qubit = Qubit.zero()
        vector = qubit.state_vector
        vector[0] = 999  # mutate the returned copy
        np.testing.assert_allclose(qubit.state_vector, [1, 0])  # unaffected

if __name__ == "__main__":
    unittest.main()
