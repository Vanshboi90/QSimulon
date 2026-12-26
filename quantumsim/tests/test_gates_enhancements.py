"""Additional pytest tests for the gates.py enhancements.

These tests cover ONLY the new functionality added on top of the existing
production module:

    * `Gate.category`
    * `functools.lru_cache`-backed parameterized matrix builders
    * the improved `Gate.__eq__` / `Gate.__hash__`
    * the explicit `__all__` public API surface

The original test suite in ``test_gates.py`` is left untouched; run both
files together, e.g.::

    pytest test_gates.py test_gates_enhancements.py -v
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import gates as gates_module
from gates import PHASE, RX, RY, RZ, Gate, get_gate


# --------------------------------------------------------------------------
# Gate.category
# --------------------------------------------------------------------------
class TestGateCategory:
    @pytest.mark.parametrize(
        "name,expected_category",
        [
            ("I", "Single Qubit"),
            ("X", "Single Qubit"),
            ("H", "Single Qubit"),
            ("CNOT", "Two Qubit"),
            ("CZ", "Two Qubit"),
            ("SWAP", "Two Qubit"),
            ("CCX", "Three Qubit"),
            ("CSWAP", "Three Qubit"),
        ],
    )
    def test_fixed_gate_category_inferred_from_num_qubits(
        self, name, expected_category
    ) -> None:
        assert get_gate(name).category == expected_category

    @pytest.mark.parametrize("builder", [RX, RY, RZ, PHASE])
    def test_parameterized_gate_category_is_parameterized(self, builder) -> None:
        assert builder(0.42).category == "Parameterized"

    def test_category_can_still_be_overridden_explicitly(self) -> None:
        # The new `category` constructor kwarg is optional and backward
        # compatible: existing call sites that omit it keep inferring
        # from num_qubits, but it can still be set explicitly if needed.
        gate = Gate(
            "Custom", "C", np.eye(4), 2, "custom gate", category="Two Qubit"
        )
        assert gate.category == "Two Qubit"

    def test_existing_constructor_calls_without_category_still_work(self) -> None:
        # Backward compatibility: the pre-existing positional/keyword
        # construction pattern must still work unchanged.
        gate = Gate("Identity", "I", np.eye(2), 1, "no-op")
        assert gate.category == "Single Qubit"

    def test_category_for_unusual_qubit_count_falls_back_gracefully(self) -> None:
        gate = Gate("Custom4", "C4", np.eye(16), 4, "4-qubit gate")
        assert gate.category == "4 Qubit"


# --------------------------------------------------------------------------
# Matrix caching
# --------------------------------------------------------------------------
class TestParameterizedMatrixCaching:
    @pytest.mark.parametrize(
        "builder_name", ["_rx_matrix", "_ry_matrix", "_rz_matrix", "_phase_matrix"]
    )
    def test_repeated_calls_with_same_angle_return_cached_array(
        self, builder_name
    ) -> None:
        builder = getattr(gates_module, builder_name)
        builder.cache_clear()
        first = builder(0.7)
        second = builder(0.7)
        assert first is second

    @pytest.mark.parametrize(
        "builder_name", ["_rx_matrix", "_ry_matrix", "_rz_matrix", "_phase_matrix"]
    )
    def test_cached_matrix_is_read_only(self, builder_name) -> None:
        builder = getattr(gates_module, builder_name)
        matrix = builder(1.1)
        with pytest.raises(ValueError):
            matrix[0, 0] = 0

    @pytest.mark.parametrize("builder", [RX, RY, RZ, PHASE])
    def test_gate_matrix_property_remains_an_independent_writable_copy(
        self, builder
    ) -> None:
        gate = builder(0.9)
        copy_a = gate.matrix
        copy_a[0, 0] = 123.0  # must not raise, and must not affect the gate
        assert gate.matrix[0, 0] != 123.0

    def test_cache_info_reports_hits_for_repeated_gate_construction(self) -> None:
        gates_module._rx_matrix.cache_clear()
        RX(0.55)
        RX(0.55)
        info = gates_module._rx_matrix.cache_info()
        assert info.hits >= 1


# --------------------------------------------------------------------------
# Improved equality / hashing
# --------------------------------------------------------------------------
class TestImprovedEquality:
    def test_equal_gates_still_compare_equal(self) -> None:
        assert get_gate("H") == get_gate("H")

    def test_gates_differing_only_in_description_are_not_equal(self) -> None:
        base = get_gate("X")
        other = Gate(base.name, base.symbol, base.matrix, base.num_qubits, "different")
        assert other != base

    def test_gates_differing_only_in_symbol_are_not_equal(self) -> None:
        base = get_gate("X")
        other = Gate(base.name, "NOT-X", base.matrix, base.num_qubits, base.description)
        assert other != base

    def test_gates_differing_only_in_matrix_are_not_equal(self) -> None:
        h = get_gate("H")
        rz_pi = RZ(math.pi)  # different matrix, but could share other fields
        assert h != rz_pi

    def test_equal_gates_have_equal_hash(self) -> None:
        a = get_gate("Z")
        b = get_gate("Z")
        assert a == b
        assert hash(a) == hash(b)

    def test_gates_with_different_description_hash_differently_or_separate_in_set(
        self,
    ) -> None:
        base = get_gate("X")
        other = Gate(base.name, base.symbol, base.matrix, base.num_qubits, "different")
        assert {base, other} == {base, other}
        assert len({base, other}) == 2


# --------------------------------------------------------------------------
# __all__ / public API surface
# --------------------------------------------------------------------------
class TestPublicApiSurface:
    def test_all_contains_exactly_the_intended_names(self) -> None:
        assert set(gates_module.__all__) == {
            "Gate",
            "GateValidationError",
            "get_gate",
            "list_available_gates",
            "RX",
            "RY",
            "RZ",
            "PHASE",
        }

    def test_all_names_are_resolvable_attributes(self) -> None:
        for name in gates_module.__all__:
            assert hasattr(gates_module, name)

    def test_star_import_does_not_expose_private_helpers(self) -> None:
        namespace: dict = {}
        exec("from gates import *", namespace)  # noqa: S102 - controlled test
        # `exec` always injects "__builtins__" into the namespace; that is
        # not a leak from gates.py itself, so it is excluded here.
        leaked_private = [
            n for n in namespace if n.startswith("_") and n != "__builtins__"
        ]
        assert leaked_private == []

    def test_star_import_does_not_expose_internal_registries(self) -> None:
        namespace: dict = {}
        exec("from gates import *", namespace)  # noqa: S102 - controlled test
        assert "GATE_REGISTRY" not in namespace
        assert "ALIASES" not in namespace
