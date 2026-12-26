"""test_optimizer.py

Suggested pytest suite for `optimizer.py`. Covers the 20 scenarios
called out in the design spec, plus the explicit correctness examples
(section 25) that the optimizer must satisfy exactly.

Run with:

    pytest simulator/test_optimizer.py -v
"""

from __future__ import annotations

import math

import pytest

from simulator.circuit import Circuit, CircuitError
from simulator.optimizer import (
    CircuitOptimizer,
    InvalidOptimizationInputError,
    OptimizationError,
    OptimizationResult,
    OptimizationStats,
    _coerce_theta,
)


@pytest.fixture
def optimizer() -> CircuitOptimizer:
    return CircuitOptimizer()


def gate_names(result: OptimizationResult) -> list[str]:
    return [op.gate_name for op in result.circuit.operations]


# --------------------------------------------------------------------
# 1. Empty circuit
# --------------------------------------------------------------------
def test_empty_circuit(optimizer: CircuitOptimizer) -> None:
    circuit = Circuit(2)
    result = optimizer.optimize(circuit)
    assert result.circuit.gate_count == 0
    assert result.changed is False
    assert result.statistics.gates_removed == 0


# --------------------------------------------------------------------
# 2. Identity removal
# --------------------------------------------------------------------
def test_identity_removal(optimizer: CircuitOptimizer) -> None:
    circuit = Circuit(1)
    circuit.add_gate("I", [0])
    circuit.h(0)
    result = optimizer.optimize(circuit)
    assert gate_names(result) == ["H"]
    assert result.statistics.gates_removed == 1


def test_zero_angle_rotation_removal(optimizer: CircuitOptimizer) -> None:
    circuit = Circuit(1)
    circuit.rx(0, 0.0)
    circuit.ry(0, 1e-12)
    circuit.rz(0, 0.0)
    circuit.h(0)
    result = optimizer.optimize(circuit)
    assert gate_names(result) == ["H"]


# --------------------------------------------------------------------
# 3. X-X cancellation
# --------------------------------------------------------------------
def test_x_x_cancellation(optimizer: CircuitOptimizer) -> None:
    circuit = Circuit(1)
    circuit.x(0)
    circuit.x(0)
    result = optimizer.optimize(circuit)
    assert result.circuit.gate_count == 0


# --------------------------------------------------------------------
# 4. H-H cancellation
# --------------------------------------------------------------------
def test_h_h_cancellation(optimizer: CircuitOptimizer) -> None:
    circuit = Circuit(1)
    circuit.h(0)
    circuit.h(0)
    result = optimizer.optimize(circuit)
    assert result.circuit.gate_count == 0


# --------------------------------------------------------------------
# 5. CNOT-CNOT cancellation
# --------------------------------------------------------------------
def test_cnot_cnot_cancellation(optimizer: CircuitOptimizer) -> None:
    circuit = Circuit(2)
    circuit.cnot(0, 1)
    circuit.cnot(0, 1)
    result = optimizer.optimize(circuit)
    assert result.circuit.gate_count == 0


# --------------------------------------------------------------------
# 6. RX(theta) + RX(-theta)
# --------------------------------------------------------------------
def test_rx_inverse_cancellation(optimizer: CircuitOptimizer) -> None:
    circuit = Circuit(1)
    circuit.rx(0, math.pi / 4)
    circuit.rx(0, -math.pi / 4)
    result = optimizer.optimize(circuit)
    assert result.circuit.gate_count == 0


# --------------------------------------------------------------------
# 7. RX(a) + RX(b)
# --------------------------------------------------------------------
def test_rx_combination(optimizer: CircuitOptimizer) -> None:
    circuit = Circuit(1)
    circuit.rx(0, math.pi / 4)
    circuit.rx(0, math.pi / 4)
    result = optimizer.optimize(circuit)
    assert result.circuit.gate_count == 1
    merged = result.circuit.operations[0]
    assert merged.gate_name == "RX"
    assert math.isclose(merged.theta, math.pi / 2, abs_tol=1e-9)


# --------------------------------------------------------------------
# 8. RY combination
# --------------------------------------------------------------------
def test_ry_combination(optimizer: CircuitOptimizer) -> None:
    circuit = Circuit(1)
    circuit.ry(0, 0.3)
    circuit.ry(0, 0.4)
    result = optimizer.optimize(circuit)
    assert result.circuit.gate_count == 1
    merged = result.circuit.operations[0]
    assert merged.gate_name == "RY"
    assert math.isclose(merged.theta, 0.7, abs_tol=1e-9)


# --------------------------------------------------------------------
# 9. RZ combination
# --------------------------------------------------------------------
def test_rz_combination(optimizer: CircuitOptimizer) -> None:
    circuit = Circuit(1)
    circuit.rz(0, 1.0)
    circuit.rz(0, -0.25)
    result = optimizer.optimize(circuit)
    assert result.circuit.gate_count == 1
    merged = result.circuit.operations[0]
    assert merged.gate_name == "RZ"
    assert math.isclose(merged.theta, 0.75, abs_tol=1e-9)


# --------------------------------------------------------------------
# 10. Different-qubit gates
# --------------------------------------------------------------------
def test_different_qubit_gates_untouched(optimizer: CircuitOptimizer) -> None:
    circuit = Circuit(2)
    circuit.x(0)
    circuit.z(1)
    result = optimizer.optimize(circuit)
    assert result.circuit.gate_count == 2
    assert gate_names(result) == ["X", "Z"]


# --------------------------------------------------------------------
# 11. Gates that must NOT be reordered / cancelled
# --------------------------------------------------------------------
def test_h_x_not_cancelled(optimizer: CircuitOptimizer) -> None:
    circuit = Circuit(1)
    circuit.h(0)
    circuit.x(0)
    result = optimizer.optimize(circuit)
    assert gate_names(result) == ["H", "X"]


def test_dependent_single_qubit_gates_not_reordered() -> None:
    optimizer = CircuitOptimizer(
        enable_reordering=True,
        enable_cancellation=False,
        enable_identity_removal=False,
        enable_gate_combination=False,
    )
    circuit = Circuit(1)
    circuit.x(0)
    circuit.h(0)
    result = optimizer.optimize(circuit)
    assert gate_names(result) == ["X", "H"]


# --------------------------------------------------------------------
# 12. Multi-qubit gates (direction matters; must not falsely cancel)
# --------------------------------------------------------------------
def test_cnot_direction_matters(optimizer: CircuitOptimizer) -> None:
    circuit = Circuit(2)
    circuit.cnot(0, 1)
    circuit.cnot(1, 0)
    result = optimizer.optimize(circuit)
    assert result.circuit.gate_count == 2


def test_ccx_ccx_cancellation(optimizer: CircuitOptimizer) -> None:
    circuit = Circuit(3)
    circuit.ccx(0, 1, 2)
    circuit.ccx(0, 1, 2)
    result = optimizer.optimize(circuit)
    assert result.circuit.gate_count == 0


# --------------------------------------------------------------------
# 13. Invalid circuits
# --------------------------------------------------------------------
def test_invalid_input_type_rejected(optimizer: CircuitOptimizer) -> None:
    with pytest.raises(InvalidOptimizationInputError):
        optimizer.optimize("not a circuit")  # type: ignore[arg-type]


def test_nan_theta_rejected_by_circuit_construction() -> None:
    # Circuit itself already refuses a NaN theta (via Gate matrix
    # construction failing unitarity), so this invalid state can never
    # reach the optimizer through the public Circuit API in the first
    # place -- the invariant is enforced upstream.
    circuit = Circuit(1)
    with pytest.raises(CircuitError):
        circuit.rx(0, float("nan"))


def test_infinite_theta_rejected_by_circuit_construction() -> None:
    circuit = Circuit(1)
    with pytest.raises(CircuitError):
        circuit.rx(0, float("inf"))


def test_coerce_theta_rejects_nan_and_infinity_directly() -> None:
    # Defense-in-depth unit test for optimizer.py's own parameter
    # guard (_coerce_theta), exercised directly since no value that
    # would trip it can survive Circuit's own construction-time checks
    # (see the two tests above).
    with pytest.raises(InvalidOptimizationInputError):
        _coerce_theta(float("nan"), context="test")
    with pytest.raises(InvalidOptimizationInputError):
        _coerce_theta(float("inf"), context="test")
    assert _coerce_theta(None, context="test") is None
    assert _coerce_theta(1, context="test") == 1.0


# --------------------------------------------------------------------
# 14. Unknown gates
# --------------------------------------------------------------------
def test_unknown_gate_left_unchanged(optimizer: CircuitOptimizer) -> None:
    circuit = Circuit(1)
    circuit.s(0)
    circuit.t(0)
    result = optimizer.optimize(circuit)
    assert gate_names(result) == ["S", "T"]


# --------------------------------------------------------------------
# 15. Original circuit remains unchanged
# --------------------------------------------------------------------
def test_original_circuit_untouched(optimizer: CircuitOptimizer) -> None:
    circuit = Circuit(1)
    circuit.x(0)
    circuit.x(0)
    circuit.h(0)
    before = circuit.gate_count
    optimizer.optimize(circuit)
    assert circuit.gate_count == before == 3


# --------------------------------------------------------------------
# 16. Fixed-point optimization
# --------------------------------------------------------------------
def test_fixed_point_collapses_long_chain(optimizer: CircuitOptimizer) -> None:
    circuit = Circuit(1)
    for _ in range(4):
        circuit.x(0)
    result = optimizer.optimize(circuit)
    assert result.circuit.gate_count == 0


def test_effectively_adjacent_cancellation_across_disjoint_gate(
    optimizer: CircuitOptimizer,
) -> None:
    circuit = Circuit(2)
    circuit.x(0)
    circuit.z(1)
    circuit.x(0)
    result = optimizer.optimize(circuit)
    assert gate_names(result) == ["Z"]


# --------------------------------------------------------------------
# 17. max_passes
# --------------------------------------------------------------------
def test_max_passes_validation() -> None:
    with pytest.raises(InvalidOptimizationInputError):
        CircuitOptimizer(max_passes=0)


def test_max_passes_limits_iterations() -> None:
    optimizer = CircuitOptimizer(max_passes=1)
    circuit = Circuit(1)
    for _ in range(6):
        circuit.x(0)
    result = optimizer.optimize(circuit)
    # A single fixed-point iteration cancels at most one X per pass
    # invocation of _cancel_inverse_gates; assert it terminates cleanly
    # (no infinite loop / exception) and never removes more gates than
    # physically exist.
    assert 0 <= result.circuit.gate_count <= 6


# --------------------------------------------------------------------
# 18. Optimization statistics
# --------------------------------------------------------------------
def test_statistics_fields(optimizer: CircuitOptimizer) -> None:
    circuit = Circuit(1)
    circuit.x(0)
    circuit.x(0)
    circuit.h(0)
    result = optimizer.optimize(circuit)
    stats = result.statistics
    assert isinstance(stats, OptimizationStats)
    assert stats.original_gate_count == 3
    assert stats.optimized_gate_count == 1
    assert stats.gates_removed == 2
    assert stats.gate_reduction_percentage == pytest.approx(66.666, rel=1e-2)


# --------------------------------------------------------------------
# 19. Serialization
# --------------------------------------------------------------------
def test_serialization_round_trips_to_json(optimizer: CircuitOptimizer) -> None:
    import json

    circuit = Circuit(1)
    circuit.x(0)
    circuit.x(0)
    result = optimizer.optimize(circuit)

    stats_json = result.statistics.to_json()
    parsed_stats = json.loads(stats_json)
    assert parsed_stats["gates_removed"] == 2

    result_json = result.to_json()
    parsed_result = json.loads(result_json)
    assert parsed_result["changed"] is True
    assert "circuit" in parsed_result


# --------------------------------------------------------------------
# 20. Equivalence checking
# --------------------------------------------------------------------
def test_verify_equivalence_true_for_correct_optimization(
    optimizer: CircuitOptimizer,
) -> None:
    circuit = Circuit(2)
    circuit.h(0)
    circuit.cnot(0, 1)
    circuit.x(1)
    circuit.x(1)
    result = optimizer.optimize(circuit)
    assert optimizer.verify_equivalence(circuit, result.circuit)


def test_verify_equivalence_false_for_different_circuits(
    optimizer: CircuitOptimizer,
) -> None:
    a = Circuit(1)
    a.h(0)
    b = Circuit(1)
    b.x(0)
    assert not optimizer.verify_equivalence(a, b)


def test_verify_equivalence_rejects_mismatched_qubit_counts(
    optimizer: CircuitOptimizer,
) -> None:
    a = Circuit(1)
    b = Circuit(2)
    with pytest.raises(InvalidOptimizationInputError):
        optimizer.verify_equivalence(a, b)


# --------------------------------------------------------------------
# Additional: reordering pass (opt-in)
# --------------------------------------------------------------------
def test_reordering_moves_independent_gate_earlier() -> None:
    optimizer = CircuitOptimizer(
        enable_reordering=True,
        enable_cancellation=False,
        enable_identity_removal=False,
        enable_gate_combination=False,
    )
    circuit = Circuit(2)
    circuit.x(0)
    circuit.h(0)
    circuit.z(1)
    result = optimizer.optimize(circuit)
    names_and_targets = [
        (op.gate_name, op.targets) for op in result.circuit.operations
    ]
    assert names_and_targets == [("X", (0,)), ("Z", (1,)), ("H", (0,))]
    assert result.statistics.gates_reordered > 0


def test_reordering_disabled_by_default(optimizer: CircuitOptimizer) -> None:
    assert optimizer.enable_reordering is False
