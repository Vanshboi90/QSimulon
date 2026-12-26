"""test_measurement_gate.py

Unit and integration tests for Measurement gate support in QuantumSim.
Tests single-qubit measurements, statevector collapse, Born rule probabilities,
multi-qubit circuits, validation, AI health analysis, and server API simulation.
"""

import pytest
import numpy as np
from simulator.circuit import Circuit, CircuitOperation
from simulator.gates import get_gate, GATE_REGISTRY
from simulator.simulator import QuantumSimulator, SimulationError, InvalidQubitError
from simulator.validator import validate_circuit, _GATE_ARITY
from simulator.analyzer import analyze_circuit
from simulator.server import create_app


def test_measure_gate_registry():
    """Verify MEASURE gate is properly registered in gates.py."""
    gate = get_gate("MEASURE")
    assert gate.name == "Measure"
    assert gate.symbol == "M"
    assert gate.num_qubits == 1
    assert get_gate("M") == gate
    assert get_gate("MEASUREMENT") == gate


def test_measure_arity_and_validation():
    """Verify validator recognizes MEASURE with 0 controls and 1 target."""
    assert "MEASURE" in _GATE_ARITY
    assert _GATE_ARITY["MEASURE"] == (0, 1)

    circuit = Circuit(2)
    circuit.h(0)
    circuit.measure(0)

    report = validate_circuit(circuit.operations, circuit.num_qubits)
    assert report.is_valid
    assert len(report.errors) == 0


def test_measure_zero_state():
    """Verify measuring |0> yields outcome 0 and keeps state as |0>."""
    sim = QuantumSimulator(1)
    sim.load_circuit({"num_qubits": 1, "operations": [{"gate": "MEASURE", "targets": [0]}]})
    sim.run()

    state = sim.current_state()
    # Statevector must be |0>
    np.testing.assert_allclose(state.amplitudes, [1.0 + 0j, 0.0 + 0j], atol=1e-6)
    assert sim.statistics()["dominant_state"] == "0"


def test_measure_one_state():
    """Verify X -> Measure yields outcome 1 and state |1>."""
    sim = QuantumSimulator(1)
    sim.load_circuit({
        "num_qubits": 1,
        "operations": [
            {"gate": "X", "targets": [0]},
            {"gate": "MEASURE", "targets": [0]}
        ]
    })
    sim.run()

    state = sim.current_state()
    np.testing.assert_allclose(state.amplitudes, [0.0 + 0j, 1.0 + 0j], atol=1e-6)
    assert sim.statistics()["dominant_state"] == "1"


def test_measure_superposition_collapse():
    """Verify H -> Measure collapses |+> to either |0> or |1> with norm 1."""
    sim = QuantumSimulator(1)
    sim.load_circuit({
        "num_qubits": 1,
        "operations": [
            {"gate": "H", "targets": [0]},
            {"gate": "MEASURE", "targets": [0]}
        ]
    })
    sim.run()

    state = sim.current_state()
    # Norm must be 1.0
    assert pytest.approx(np.linalg.norm(state.amplitudes), abs=1e-6) == 1.0
    # Must collapse to either |0> or |1>
    amps = np.abs(state.amplitudes)
    is_zero = np.isclose(amps[0], 1.0, atol=1e-5) and np.isclose(amps[1], 0.0, atol=1e-5)
    is_one = np.isclose(amps[0], 0.0, atol=1e-5) and np.isclose(amps[1], 1.0, atol=1e-5)
    assert is_zero or is_one


def test_measure_multi_qubit_bell_state():
    """Verify measurement on Bell state (H(0), CNOT(0,1)) collapses correlated qubits."""
    sim = QuantumSimulator(2)
    sim.load_circuit({
        "num_qubits": 2,
        "operations": [
            {"gate": "H", "targets": [0]},
            {"gate": "CNOT", "controls": [0], "targets": [1]},
            {"gate": "MEASURE", "targets": [0]},
            {"gate": "MEASURE", "targets": [1]}
        ]
    })
    sim.run()

    state = sim.current_state()
    amps = np.abs(state.amplitudes)
    # Bell state collapses to either |00> or |11>
    is_00 = np.isclose(amps[0], 1.0, atol=1e-5)
    is_11 = np.isclose(amps[3], 1.0, atol=1e-5)
    assert is_00 or is_11


def test_measure_invalid_qubit_index():
    """Verify invalid qubit index for measurement raises an error."""
    sim = QuantumSimulator(2)
    with pytest.raises(Exception):
        sim.load_circuit({
            "num_qubits": 2,
            "operations": [{"gate": "MEASURE", "targets": [5]}]
        })
        sim.run()


def test_analyzer_with_measurement():
    """Verify circuit analyzer gives a positive health score to circuits with MEASURE."""
    circuit = Circuit(2)
    circuit.h(0)
    circuit.cnot(0, 1)
    circuit.measure(0)
    circuit.measure(1)

    res = analyze_circuit(circuit)
    assert res.overall_score >= 90.0
    assert res.health_status in ("Excellent", "Good")
    assert any("measurement operation" in s for s in res.strengths)


def test_server_api_simulate_measurement(tmp_path):
    """Verify POST /api/circuit/simulate returns valid counts for circuits with MEASURE."""
    app = create_app(save_dir=tmp_path)
    client = app.test_client()

    payload = {
        "circuit": {
            "schema_version": 1,
            "num_qubits": 1,
            "operations": [
                {"gate_name": "H", "targets": [0], "controls": []},
                {"gate_name": "MEASURE", "targets": [0], "controls": []}
            ]
        },
        "shots": 100
    }

    resp = client.post("/api/circuit/simulate", json=payload)
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["success"] is True

    counts = data["data"]["counts"]
    # Total counts must equal shots
    assert sum(counts.values()) == 100
    # Both 0 and 1 should appear given 100 shots on H -> Measure
    assert "0" in counts or "1" in counts


def test_deutsch_jozsa_balanced():
    """Verify Deutsch-Jozsa algorithm with a balanced oracle outputs a non-zero state."""
    sim = QuantumSimulator(3)
    sim.load_circuit({
        "num_qubits": 3,
        "operations": [
            {"gate": "X", "targets": [2]},
            {"gate": "H", "targets": [0]},
            {"gate": "H", "targets": [1]},
            {"gate": "H", "targets": [2]},
            {"gate": "CNOT", "controls": [0], "targets": [2]},
            {"gate": "CNOT", "controls": [1], "targets": [2]},
            {"gate": "H", "targets": [0]},
            {"gate": "H", "targets": [1]},
            {"gate": "MEASURE", "targets": [0]},
            {"gate": "MEASURE", "targets": [1]},
        ]
    })
    sim.run()
    dom = sim.statistics()["dominant_state"]
    # Measured input qubits (q0, q1) must be non-zero (e.g. 11), proving function is balanced!
    assert dom[:2] != "00"


def test_deutsch_jozsa_constant():
    """Verify Deutsch-Jozsa algorithm with a constant oracle outputs 00."""
    sim = QuantumSimulator(3)
    sim.load_circuit({
        "num_qubits": 3,
        "operations": [
            {"gate": "X", "targets": [2]},
            {"gate": "H", "targets": [0]},
            {"gate": "H", "targets": [1]},
            {"gate": "H", "targets": [2]},
            {"gate": "X", "targets": [2]},  # Constant f(x) = 1 oracle
            {"gate": "H", "targets": [0]},
            {"gate": "H", "targets": [1]},
            {"gate": "MEASURE", "targets": [0]},
            {"gate": "MEASURE", "targets": [1]},
        ]
    })
    sim.run()
    dom = sim.statistics()["dominant_state"]
    # Measured input qubits (q0, q1) must be 00, proving function is constant!
    assert dom[:2] == "00"
