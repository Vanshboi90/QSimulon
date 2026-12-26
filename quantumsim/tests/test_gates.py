"""Pytest suite for ``gates.py``.

Run with::

    pytest test_gates.py -v

These tests only exercise gate *definition* (matrices, metadata,
validation, serialization, lookup). They never apply a gate to a state --
that is the job of ``gate_engine.py`` and its own test suite.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from gates import (
    Gate,
    GateValidationError,
    PHASE,
    RX,
    RY,
    RZ,
    get_gate,
    list_available_gates,
)


# --------------------------------------------------------------------------
# Construction & validation
# --------------------------------------------------------------------------
class TestGateConstruction:
    def test_valid_gate_constructs(self) -> None:
        gate = Gate("Identity", "I", np.eye(2), 1, "no-op")
        assert gate.name == "Identity"
        assert gate.symbol == "I"
        assert gate.num_qubits == 1
        assert gate.number_of_qubits == 1
        assert gate.dimension == 2
        assert gate.description == "no-op"

    def test_non_square_matrix_raises(self) -> None:
        with pytest.raises(GateValidationError):
            Gate("bad", "B", np.array([[1, 2, 3], [4, 5, 6]]), 1)

    def test_non_unitary_matrix_raises(self) -> None:
        with pytest.raises(GateValidationError):
            Gate("bad", "B", np.array([[1, 2], [3, 4]]), 1)

    def test_dimension_mismatch_raises(self) -> None:
        # 2x2 identity is unitary and square, but wrong size for 2 qubits.
        with pytest.raises(GateValidationError):
            Gate("bad", "B", np.eye(2), 2)

    @pytest.mark.parametrize("bad_n", [0, -1, 1.5, "1"])
    def test_invalid_num_qubits_raises(self, bad_n) -> None:
        with pytest.raises(ValueError):
            Gate("bad", "B", np.eye(2), bad_n)  # type: ignore[arg-type]

    def test_matrix_is_defensively_copied(self) -> None:
        gate = get_gate("X")
        m = gate.matrix
        m[0, 0] = 99
        # Mutating the returned copy must not affect the gate's internal matrix.
        assert gate.matrix[0, 0] == 0


# --------------------------------------------------------------------------
# Standard single-qubit gates
# --------------------------------------------------------------------------
class TestSingleQubitGates:
    @pytest.mark.parametrize(
        "name,expected",
        [
            ("I", np.eye(2)),
            ("X", np.array([[0, 1], [1, 0]])),
            ("Y", np.array([[0, -1j], [1j, 0]])),
            ("Z", np.array([[1, 0], [0, -1]])),
            ("H", (1 / math.sqrt(2)) * np.array([[1, 1], [1, -1]])),
            ("S", np.array([[1, 0], [0, 1j]])),
            ("SDG", np.array([[1, 0], [0, -1j]])),
        ],
    )
    def test_matrix_values(self, name, expected) -> None:
        gate = get_gate(name)
        np.testing.assert_allclose(gate.matrix, expected, atol=1e-8)
        assert gate.num_qubits == 1

    def test_t_and_t_dagger_are_inverses(self) -> None:
        t = get_gate("T")
        tdg = get_gate("TDG")
        product = t.matrix @ tdg.matrix
        np.testing.assert_allclose(product, np.eye(2), atol=1e-8)

    def test_s_squared_equals_z(self) -> None:
        s = get_gate("S")
        z = get_gate("Z")
        np.testing.assert_allclose(s.matrix @ s.matrix, z.matrix, atol=1e-8)

    def test_hadamard_is_self_inverse(self) -> None:
        h = get_gate("H")
        np.testing.assert_allclose(h.matrix @ h.matrix, np.eye(2), atol=1e-8)

    def test_all_single_qubit_gates_are_unitary(self) -> None:
        for name in ["I", "X", "Y", "Z", "H", "S", "SDG", "T", "TDG"]:
            gate = get_gate(name)
            product = gate.matrix @ gate.matrix.conj().T
            np.testing.assert_allclose(product, np.eye(2), atol=1e-8)


# --------------------------------------------------------------------------
# Parameterized gates
# --------------------------------------------------------------------------
class TestParameterizedGates:
    def test_rx_zero_is_identity(self) -> None:
        np.testing.assert_allclose(RX(0).matrix, np.eye(2), atol=1e-8)

    def test_ry_zero_is_identity(self) -> None:
        np.testing.assert_allclose(RY(0).matrix, np.eye(2), atol=1e-8)

    def test_rz_zero_is_identity(self) -> None:
        np.testing.assert_allclose(RZ(0).matrix, np.eye(2), atol=1e-8)

    def test_rx_pi_matches_x_up_to_global_phase(self) -> None:
        rx_pi = RX(math.pi).matrix
        x = get_gate("X").matrix
        # RX(pi) = -i * X
        np.testing.assert_allclose(rx_pi, -1j * x, atol=1e-8)

    def test_phase_zero_is_identity(self) -> None:
        np.testing.assert_allclose(PHASE(0).matrix, np.eye(2), atol=1e-8)

    def test_phase_pi_matches_z(self) -> None:
        np.testing.assert_allclose(
            PHASE(math.pi).matrix, get_gate("Z").matrix, atol=1e-8
        )

    @pytest.mark.parametrize("builder", [RX, RY, RZ, PHASE])
    def test_parameterized_gates_are_unitary_for_random_angles(self, builder) -> None:
        for theta in [0.0, 0.3, 1.0, math.pi, 2 * math.pi, -1.7]:
            gate = builder(theta)
            product = gate.matrix @ gate.matrix.conj().T
            np.testing.assert_allclose(product, np.eye(2), atol=1e-8)

    def test_get_gate_requires_theta_for_parameterized(self) -> None:
        with pytest.raises(ValueError):
            get_gate("RX")

    def test_get_gate_with_theta_for_parameterized(self) -> None:
        gate = get_gate("RX", theta=math.pi / 2)
        np.testing.assert_allclose(gate.matrix, RX(math.pi / 2).matrix, atol=1e-8)


# --------------------------------------------------------------------------
# Two-qubit gates
# --------------------------------------------------------------------------
class TestTwoQubitGates:
    def test_cnot_matrix(self) -> None:
        expected = np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]]
        )
        np.testing.assert_allclose(get_gate("CNOT").matrix, expected, atol=1e-8)

    def test_cz_matrix(self) -> None:
        expected = np.diag([1, 1, 1, -1])
        np.testing.assert_allclose(get_gate("CZ").matrix, expected, atol=1e-8)

    def test_swap_matrix(self) -> None:
        expected = np.array(
            [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]]
        )
        np.testing.assert_allclose(get_gate("SWAP").matrix, expected, atol=1e-8)

    def test_two_qubit_gates_are_unitary(self) -> None:
        for name in ["CNOT", "CZ", "SWAP"]:
            gate = get_gate(name)
            assert gate.num_qubits == 2
            product = gate.matrix @ gate.matrix.conj().T
            np.testing.assert_allclose(product, np.eye(4), atol=1e-8)

    def test_double_cnot_is_identity(self) -> None:
        cnot = get_gate("CNOT").matrix
        np.testing.assert_allclose(cnot @ cnot, np.eye(4), atol=1e-8)

    def test_double_swap_is_identity(self) -> None:
        swap = get_gate("SWAP").matrix
        np.testing.assert_allclose(swap @ swap, np.eye(4), atol=1e-8)


# --------------------------------------------------------------------------
# Three-qubit gates
# --------------------------------------------------------------------------
class TestThreeQubitGates:
    def test_toffoli_only_flips_when_both_controls_are_one(self) -> None:
        toffoli = get_gate("CCX").matrix
        for state in range(8):
            basis = np.zeros(8)
            basis[state] = 1
            result = toffoli @ basis
            out_state = int(np.argmax(result))
            bits = format(state, "03b")
            if bits[:2] == "11":
                assert out_state == state ^ 1  # target flipped
            else:
                assert out_state == state  # unchanged

    def test_fredkin_only_swaps_when_control_is_one(self) -> None:
        fredkin = get_gate("CSWAP").matrix
        for state in range(8):
            basis = np.zeros(8)
            basis[state] = 1
            result = fredkin @ basis
            out_state = int(np.argmax(result))
            bits = format(state, "03b")
            if bits[0] == "1":
                swapped = bits[0] + bits[2] + bits[1]
                assert out_state == int(swapped, 2)
            else:
                assert out_state == state

    def test_three_qubit_gates_are_unitary(self) -> None:
        for name in ["CCX", "CSWAP"]:
            gate = get_gate(name)
            assert gate.num_qubits == 3
            product = gate.matrix @ gate.matrix.conj().T
            np.testing.assert_allclose(product, np.eye(8), atol=1e-8)

    def test_double_toffoli_is_identity(self) -> None:
        toffoli = get_gate("TOFFOLI").matrix
        np.testing.assert_allclose(toffoli @ toffoli, np.eye(8), atol=1e-8)


# --------------------------------------------------------------------------
# Aliases and lookup
# --------------------------------------------------------------------------
class TestGetGateAndAliases:
    @pytest.mark.parametrize(
        "alias,canonical",
        [
            ("id", "I"),
            ("identity", "I"),
            ("not", "X"),
            ("hadamard", "H"),
            ("cx", "CNOT"),
            ("toffoli", "CCX"),
            ("ccnot", "CCX"),
            ("fredkin", "CSWAP"),
        ],
    )
    def test_aliases_resolve_to_same_gate(self, alias, canonical) -> None:
        via_alias = get_gate(alias)
        via_canonical = get_gate(canonical)
        assert via_alias == via_canonical

    def test_lookup_is_case_insensitive(self) -> None:
        assert get_gate("h") == get_gate("H") == get_gate("Hadamard")

    def test_unknown_gate_raises(self) -> None:
        with pytest.raises(ValueError):
            get_gate("not_a_real_gate")

    def test_list_available_gates_contains_expected_entries(self) -> None:
        gates = list_available_gates()
        for expected in ["H", "X", "Y", "Z", "CNOT", "CZ", "SWAP", "CCX", "CSWAP"]:
            assert expected in gates
        for expected in ["RX(theta)", "RY(theta)", "RZ(theta)", "PHASE(theta)"]:
            assert expected in gates

    def test_list_available_gates_has_no_duplicates(self) -> None:
        gates = list_available_gates()
        assert len(gates) == len(set(gates))

    def test_list_available_gates_fixed_and_parameterized_sections_sorted(
        self,
    ) -> None:
        gates = list_available_gates()
        fixed = [g for g in gates if not g.endswith("(theta)")]
        parameterized = [g for g in gates if g.endswith("(theta)")]
        assert fixed == sorted(fixed)
        assert parameterized == sorted(parameterized)


# --------------------------------------------------------------------------
# Serialization
# --------------------------------------------------------------------------
class TestSerialization:
    @pytest.mark.parametrize("name", ["I", "X", "Y", "Z", "H", "CNOT", "CCX"])
    def test_round_trip_preserves_gate(self, name) -> None:
        original = get_gate(name)
        restored = Gate.from_dict(original.to_dict())
        assert restored == original
        assert restored.name == original.name
        assert restored.symbol == original.symbol
        assert restored.num_qubits == original.num_qubits
        np.testing.assert_allclose(restored.matrix, original.matrix, atol=1e-8)

    def test_to_dict_is_json_serializable(self) -> None:
        import json

        gate = get_gate("Y")  # has complex entries
        json_str = json.dumps(gate.to_dict())
        restored = Gate.from_dict(json.loads(json_str))
        assert restored == gate

    def test_from_dict_rejects_invalid_matrix(self) -> None:
        data = get_gate("H").to_dict()
        data["matrix"] = [[[1, 0], [2, 0]], [[3, 0], [4, 0]]]  # not unitary
        with pytest.raises(GateValidationError):
            Gate.from_dict(data)


# --------------------------------------------------------------------------
# Equality, hashing, pretty printing
# --------------------------------------------------------------------------
class TestDunderMethods:
    def test_equal_gates_compare_equal(self) -> None:
        assert get_gate("X") == get_gate("X")

    def test_different_gates_compare_unequal(self) -> None:
        assert get_gate("X") != get_gate("Y")

    def test_equality_against_non_gate_returns_not_implemented(self) -> None:
        assert (get_gate("X") == "X") is False

    def test_repr_contains_key_metadata(self) -> None:
        text = repr(get_gate("H"))
        assert "Hadamard" in text  # repr includes the `name` field value
        assert "name=" in text and "num_qubits=" in text

    def test_str_contains_matrix_and_description(self) -> None:
        text = str(get_gate("X"))
        assert "Pauli-X" in text
        assert "matrix" in text

    def test_gates_are_hashable(self) -> None:
        gate_set = {get_gate("X"), get_gate("Y"), get_gate("X")}
        assert len(gate_set) == 2
