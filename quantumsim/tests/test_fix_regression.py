"""
test_fix_regression.py

Comprehensive regression test suite for QuantumSim simulation outputs.
Verifies all 6 mandatory regression tests and dynamic output calculations.
"""

import math
import numpy as np
import pytest

from simulator.circuit import Circuit
from simulator.simulator import QuantumSimulator
from simulator.metrics import compute_circuit_metrics


class TestQuantumSimRegression:

    def test_1_empty_circuit(self):
        """Test 1: Empty Circuit (2 qubits, 0 gates)"""
        sim = QuantumSimulator(2)

        stats = sim.statistics()
        assert stats["total_gates"] == 0
        assert stats["single_qubit_gates"] == 0
        assert stats["multi_qubit_gates"] == 0
        assert stats["active_qubits"] == 0
        assert stats["qubit_utilization"] == 0.0
        assert stats["circuit_depth"] == 0
        assert stats["purity"] == 1.0

        probs = sim.probabilities()
        assert math.isclose(probs["|00>"], 1.0, abs_tol=1e-9)
        assert math.isclose(probs.get("|01>", 0), 0.0, abs_tol=1e-9)
        assert math.isclose(probs.get("|10>", 0), 0.0, abs_tol=1e-9)
        assert math.isclose(probs.get("|11>", 0), 0.0, abs_tol=1e-9)

        # Bloch vector for q0 and q1 in |00> state
        b0 = sim.bloch_data(0)
        assert math.isclose(b0["z"], 1.0, abs_tol=1e-9)
        assert math.isclose(b0["length"], 1.0, abs_tol=1e-9)
        assert math.isclose(b0["purity"], 1.0, abs_tol=1e-9)

    def test_2_single_x_gate(self):
        """Test 2: Single X Gate (X on q0)"""
        circuit = Circuit(2)
        circuit.x(0)

        sim = QuantumSimulator(2)
        sim.load_circuit(circuit)
        sim.run()

        stats = sim.statistics()
        assert stats["total_gates"] == 1
        assert stats["single_qubit_gates"] == 1
        assert stats["multi_qubit_gates"] == 0
        assert stats["active_qubits"] == 1
        assert stats["active_qubit_indices"] == [0]
        assert math.isclose(stats["qubit_utilization"], 50.0, abs_tol=1e-9)

        probs = sim.probabilities()
        assert math.isclose(probs["|10>"], 1.0, abs_tol=1e-9)
        assert math.isclose(probs.get("|00>", 0), 0.0, abs_tol=1e-9)

        b0 = sim.bloch_data(0)
        assert math.isclose(b0["z"], -1.0, abs_tol=1e-9)
        assert math.isclose(b0["length"], 1.0, abs_tol=1e-9)

    def test_3_single_h_gate(self):
        """Test 3: Single H Gate (H on q0)"""
        circuit = Circuit(2)
        circuit.h(0)

        sim = QuantumSimulator(2)
        sim.load_circuit(circuit)
        sim.run()

        stats = sim.statistics()
        assert stats["total_gates"] == 1
        assert stats["single_qubit_gates"] == 1
        assert stats["multi_qubit_gates"] == 0
        assert stats["active_qubits"] == 1

        probs = sim.probabilities()
        assert math.isclose(probs["|00>"], 0.5, abs_tol=1e-9)
        assert math.isclose(probs["|10>"], 0.5, abs_tol=1e-9)

        b0 = sim.bloch_data(0)
        assert math.isclose(b0["x"], 1.0, abs_tol=1e-9)
        assert math.isclose(b0["z"], 0.0, abs_tol=1e-9)
        assert math.isclose(b0["length"], 1.0, abs_tol=1e-9)

    def test_4_bell_state(self):
        """Test 4: Bell State (H on q0, CNOT on q0, q1)"""
        circuit = Circuit(2)
        circuit.h(0)
        circuit.cnot(0, 1)

        sim = QuantumSimulator(2)
        sim.load_circuit(circuit)
        sim.run()

        stats = sim.statistics()
        assert stats["total_gates"] == 2
        assert stats["single_qubit_gates"] == 1
        assert stats["multi_qubit_gates"] == 1
        assert stats["active_qubits"] == 2
        assert stats["active_qubit_indices"] == [0, 1]
        assert math.isclose(stats["qubit_utilization"], 100.0, abs_tol=1e-9)
        assert stats["circuit_depth"] == 2
        assert stats["purity"] == 1.0

        probs = sim.probabilities()
        assert math.isclose(probs["|00>"], 0.5, abs_tol=1e-9)
        assert math.isclose(probs["|11>"], 0.5, abs_tol=1e-9)
        assert math.isclose(probs.get("|01>", 0), 0.0, abs_tol=1e-9)
        assert math.isclose(probs.get("|10>", 0), 0.0, abs_tol=1e-9)

        # Qubit 0 reduced state is maximally mixed: rho = I/2
        b0 = sim.bloch_data(0)
        assert math.isclose(b0["x"], 0.0, abs_tol=1e-9)
        assert math.isclose(b0["y"], 0.0, abs_tol=1e-9)
        assert math.isclose(b0["z"], 0.0, abs_tol=1e-9)
        assert math.isclose(b0["length"], 0.0, abs_tol=1e-9)
        assert math.isclose(b0["reduced_purity"], 0.5, abs_tol=1e-9)
        assert b0["theta"] is None
        assert b0["phi"] is None
        assert b0["has_valid_direction"] is False

        # Qubit 1 reduced state is also maximally mixed
        b1 = sim.bloch_data(1)
        assert math.isclose(b1["length"], 0.0, abs_tol=1e-9)
        assert math.isclose(b1["reduced_purity"], 0.5, abs_tol=1e-9)
        assert b1["theta"] is None
        assert b1["phi"] is None

    def test_5_cnot_only(self):
        """Test 5: CNOT Only (CNOT on q0, q1 starting from |00>)"""
        circuit = Circuit(2)
        circuit.cnot(0, 1)

        sim = QuantumSimulator(2)
        sim.load_circuit(circuit)
        sim.run()

        stats = sim.statistics()
        assert stats["total_gates"] == 1
        assert stats["single_qubit_gates"] == 0
        assert stats["multi_qubit_gates"] == 1
        assert stats["active_qubits"] == 2

        probs = sim.probabilities()
        assert math.isclose(probs["|00>"], 1.0, abs_tol=1e-9)

    def test_6_parallel_gates(self):
        """Test 6: Parallel Gates (H on q0, H on q1)"""
        circuit = Circuit(2)
        circuit.h(0)
        circuit.h(1)

        sim = QuantumSimulator(2)
        sim.load_circuit(circuit)
        sim.run()

        stats = sim.statistics()
        assert stats["total_gates"] == 2
        assert stats["single_qubit_gates"] == 2
        assert stats["multi_qubit_gates"] == 0
        assert stats["active_qubits"] == 2
        assert stats["circuit_depth"] == 1  # Scheduled in parallel!

        probs = sim.probabilities()
        assert math.isclose(probs["|00>"], 0.25, abs_tol=1e-9)
        assert math.isclose(probs["|01>"], 0.25, abs_tol=1e-9)
        assert math.isclose(probs["|10>"], 0.25, abs_tol=1e-9)
        assert math.isclose(probs["|11>"], 0.25, abs_tol=1e-9)

    def test_7_multi_qubit_gates(self):
        """Test 7: Multi-Qubit Gates (CZ, SWAP, CCX)"""
        circuit = Circuit(3)
        circuit.x(0)
        circuit.h(1)
        circuit.cz(0, 1)
        circuit.swap(0, 2)

        sim = QuantumSimulator(3)
        sim.load_circuit(circuit)
        sim.run()

        stats = sim.statistics()
        assert stats["total_gates"] == 4
        assert stats["single_qubit_gates"] == 2
        assert stats["multi_qubit_gates"] == 2
        assert stats["active_qubits"] == 3
        assert math.isclose(stats["qubit_utilization"], 100.0, abs_tol=1e-9)
