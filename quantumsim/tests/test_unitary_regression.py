"""
test_unitary_regression.py

Comprehensive mathematical and structural regression tests for QuantumSim's
dynamic Unitary Transformation Matrix (U) calculation engine.
"""

import math
import numpy as np
import pytest

from simulator.circuit import Circuit
from simulator.simulator import QuantumSimulator


class TestUnitaryTransformationMatrix:

    def test_1_empty_circuit_unitary(self):
        """Test 1: Empty Circuit produces Identity matrix I_(2^n)"""
        for n in [1, 2, 3, 4]:
            sim = QuantumSimulator(n)
            u_data = sim.compute_unitary()

            dim = 1 << n
            assert u_data["num_qubits"] == n
            assert u_data["dim_size"] == dim
            assert u_data["dimension"] == f"{dim} × {dim}"
            assert u_data["is_unitary"] is True

            # Convert raw_matrix to numpy array for math checks
            raw = u_data["raw_matrix"]
            U = np.zeros((dim, dim), dtype=complex)
            for i in range(dim):
                for j in range(dim):
                    U[i, j] = raw[i][j]["re"] + 1j * raw[i][j]["im"]

            assert np.allclose(U, np.eye(dim), atol=1e-8)

            # Check U |0..0> == simulator statevector
            initial_state = np.zeros(dim, dtype=complex)
            initial_state[0] = 1.0
            computed_state = U @ initial_state
            assert np.allclose(computed_state, sim.amplitudes(), atol=1e-8)

    def test_2_bell_state_unitary(self):
        """Test 2: Bell State Circuit (H(q0) -> CNOT(q0, q1))"""
        circuit = Circuit(2)
        circuit.h(0)
        circuit.cnot(0, 1)

        sim = QuantumSimulator(2)
        sim.load_circuit(circuit)
        sim.run()

        u_data = sim.compute_unitary()
        assert u_data["dim_size"] == 4
        assert u_data["dimension"] == "4 × 4"
        assert u_data["is_unitary"] is True

        raw = u_data["raw_matrix"]
        U = np.zeros((4, 4), dtype=complex)
        for i in range(4):
            for j in range(4):
                U[i, j] = raw[i][j]["re"] + 1j * raw[i][j]["im"]

        # Check U^dagger U = I_4
        assert np.allclose(U.conj().T @ U, np.eye(4), atol=1e-8)

        # Check U |00> produces Bell state (|00> + |11>)/sqrt(2)
        initial_state = np.array([1, 0, 0, 0], dtype=complex)
        computed_state = U @ initial_state
        expected_bell = np.array([1 / math.sqrt(2), 0, 0, 1 / math.sqrt(2)], dtype=complex)

        assert np.allclose(computed_state, expected_bell, atol=1e-8)
        assert np.allclose(computed_state, sim.amplitudes(), atol=1e-8)

    def test_3_single_x_gate_unitary(self):
        """Test 3: Single X gate on q0 in 2-qubit register"""
        circuit = Circuit(2)
        circuit.x(0)

        sim = QuantumSimulator(2)
        sim.load_circuit(circuit)
        sim.run()

        u_data = sim.compute_unitary()
        assert u_data["is_unitary"] is True

        raw = u_data["raw_matrix"]
        U = np.zeros((4, 4), dtype=complex)
        for i in range(4):
            for j in range(4):
                U[i, j] = raw[i][j]["re"] + 1j * raw[i][j]["im"]

        # Check U |00> == simulator statevector (|10> state)
        initial_state = np.array([1, 0, 0, 0], dtype=complex)
        computed_state = U @ initial_state
        assert np.allclose(computed_state, sim.amplitudes(), atol=1e-8)

    def test_4_single_h_gate_unitary(self):
        """Test 4: Single H gate on q0 in 2-qubit register"""
        circuit = Circuit(2)
        circuit.h(0)

        sim = QuantumSimulator(2)
        sim.load_circuit(circuit)
        sim.run()

        u_data = sim.compute_unitary()
        assert u_data["is_unitary"] is True

        raw = u_data["raw_matrix"]
        U = np.zeros((4, 4), dtype=complex)
        for i in range(4):
            for j in range(4):
                U[i, j] = raw[i][j]["re"] + 1j * raw[i][j]["im"]

        initial_state = np.array([1, 0, 0, 0], dtype=complex)
        computed_state = U @ initial_state
        assert np.allclose(computed_state, sim.amplitudes(), atol=1e-8)

    def test_5_multi_qubit_gates_unitary(self):
        """Test 5: Multi-qubit gates (CZ, SWAP, CCX, CSWAP)"""
        circuit = Circuit(3)
        circuit.x(0)
        circuit.h(1)
        circuit.cz(0, 1)
        circuit.swap(0, 2)
        circuit.ccx(0, 1, 2)

        sim = QuantumSimulator(3)
        sim.load_circuit(circuit)
        sim.run()

        u_data = sim.compute_unitary()
        assert u_data["dim_size"] == 8
        assert u_data["dimension"] == "8 × 8"
        assert u_data["is_unitary"] is True

        raw = u_data["raw_matrix"]
        U = np.zeros((8, 8), dtype=complex)
        for i in range(8):
            for j in range(8):
                U[i, j] = raw[i][j]["re"] + 1j * raw[i][j]["im"]

        # U^dagger U = I_8
        assert np.allclose(U.conj().T @ U, np.eye(8), atol=1e-8)

        # U |000> == simulator statevector
        initial_state = np.zeros(8, dtype=complex)
        initial_state[0] = 1.0
        computed_state = U @ initial_state
        assert np.allclose(computed_state, sim.amplitudes(), atol=1e-8)

    def test_6_3qubit_ghz_unitary(self):
        """Test 6: 3-Qubit GHZ State (|000> + |111>)/sqrt(2)"""
        circuit = Circuit(3)
        circuit.h(0)
        circuit.cnot(0, 1)
        circuit.cnot(1, 2)

        sim = QuantumSimulator(3)
        sim.load_circuit(circuit)
        sim.run()

        u_data = sim.compute_unitary()
        assert u_data["dim_size"] == 8
        assert u_data["is_unitary"] is True

        raw = u_data["raw_matrix"]
        U = np.zeros((8, 8), dtype=complex)
        for i in range(8):
            for j in range(8):
                U[i, j] = raw[i][j]["re"] + 1j * raw[i][j]["im"]

        initial_state = np.zeros(8, dtype=complex)
        initial_state[0] = 1.0
        computed_state = U @ initial_state

        expected_ghz = np.zeros(8, dtype=complex)
        expected_ghz[0] = 1 / math.sqrt(2)
        expected_ghz[7] = 1 / math.sqrt(2)

        assert np.allclose(computed_state, expected_ghz, atol=1e-8)
        assert np.allclose(computed_state, sim.amplitudes(), atol=1e-8)

    def test_7_4qubit_circuit_unitary(self):
        """Test 7: 4-Qubit Circuit (16x16 matrix)"""
        circuit = Circuit(4)
        circuit.h(0)
        circuit.cnot(0, 1)
        circuit.cnot(1, 2)
        circuit.cnot(2, 3)

        sim = QuantumSimulator(4)
        sim.load_circuit(circuit)
        sim.run()

        u_data = sim.compute_unitary()
        assert u_data["dim_size"] == 16
        assert u_data["dimension"] == "16 × 16"
        assert u_data["is_unitary"] is True

        raw = u_data["raw_matrix"]
        U = np.zeros((16, 16), dtype=complex)
        for i in range(16):
            for j in range(16):
                U[i, j] = raw[i][j]["re"] + 1j * raw[i][j]["im"]

        assert np.allclose(U.conj().T @ U, np.eye(16), atol=1e-8)

        initial_state = np.zeros(16, dtype=complex)
        initial_state[0] = 1.0
        computed_state = U @ initial_state
        assert np.allclose(computed_state, sim.amplitudes(), atol=1e-8)
