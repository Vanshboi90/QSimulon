"""
tests/test_utils.py
"""

import numpy as np
import pytest
from simulator import utils as u

@pytest.fixture
def pauli_x() -> np.ndarray:
    return np.array([[0, 1], [1, 0]], dtype=complex)

@pytest.fixture
def pauli_z() -> np.ndarray:
    return np.array([[1, 0], [0, -1]], dtype=complex)

@pytest.fixture
def hadamard() -> np.ndarray:
    return (1 / np.sqrt(2)) * np.array([[1, 1], [1, -1]], dtype=complex)

@pytest.fixture
def s_gate() -> np.ndarray:
    """The S (phase) gate: Hermitian-but-not-unitary's opposite case --
    unitary but NOT Hermitian, useful as a discriminating test fixture."""
    return np.array([[1, 0], [0, 1j]], dtype=complex)

class TestIdentity:
    def test_shape_and_values_single_qubit(self):
        result = u.identity(1)
        assert result.shape == (2, 2)
        assert np.allclose(result, np.eye(2))

    def test_shape_for_multi_qubit(self):
        result = u.identity(3)
        assert result.shape == (8, 8)
        assert np.allclose(result, np.eye(8))

    @pytest.mark.parametrize("bad_input", [0, -1, -5])
    def test_rejects_non_positive_int(self, bad_input):
        with pytest.raises(ValueError):
            u.identity(bad_input)

    def test_rejects_non_integer(self):
        with pytest.raises(ValueError):
            u.identity(2.5)

    def test_large_register(self):
        """Identity for a fairly large register should still be a fast,
        correct, dense identity matrix."""
        result = u.identity(10)  # 1024 x 1024
        assert result.shape == (1024, 1024)
        assert u.is_identity(result)

    def test_identity_is_neutral_under_matrix_multiplication(self, hadamard):
        result = u.identity(1) @ hadamard
        assert np.allclose(result, hadamard)

class TestDagger:
    def test_hermitian_matrix_is_its_own_dagger(self, pauli_x, pauli_z):
        assert np.allclose(u.dagger(pauli_x), pauli_x)
        assert np.allclose(u.dagger(pauli_z), pauli_z)

    def test_non_hermitian_matrix(self, s_gate):
        expected = np.array([[1, 0], [0, -1j]], dtype=complex)
        assert np.allclose(u.dagger(s_gate), expected)

    def test_double_dagger_is_identity_operation(self, s_gate):
        assert np.allclose(u.dagger(u.dagger(s_gate)), s_gate)

    def test_rejects_non_2d_input(self):
        with pytest.raises(ValueError):
            u.dagger(np.array([1, 2, 3]))

    def test_does_not_mutate_input(self, s_gate):
        original = s_gate.copy()
        _ = u.dagger(s_gate)
        assert np.array_equal(s_gate, original)

    def test_rectangular_matrix(self):
        m = np.array([[1, 2, 3], [4, 5, 6]], dtype=complex)
        result = u.dagger(m)
        assert result.shape == (3, 2)

class TestMatrixPredicates:
    def test_is_square_matrix_true(self):
        assert u.is_square_matrix(np.eye(5))

    def test_is_square_matrix_false_for_rectangular(self):
        assert not u.is_square_matrix(np.zeros((2, 3)))

    def test_is_square_matrix_false_for_1d(self):
        assert not u.is_square_matrix(np.array([1, 2, 3]))

    def test_is_hermitian_true(self, pauli_x, pauli_z):
        assert u.is_hermitian(pauli_x)
        assert u.is_hermitian(pauli_z)

    def test_is_hermitian_false(self, s_gate):
        assert not u.is_hermitian(s_gate)

    def test_is_hermitian_false_for_non_square(self):
        assert not u.is_hermitian(np.zeros((2, 3)))

    def test_is_identity_true_for_eye(self):
        assert u.is_identity(np.eye(4))

    def test_is_identity_true_after_x_squared(self, pauli_x):
        assert u.is_identity(pauli_x @ pauli_x)

    def test_is_identity_false(self, pauli_x):
        assert not u.is_identity(pauli_x)

    def test_is_identity_false_for_non_square(self):
        assert not u.is_identity(np.zeros((2, 3)))

    def test_numerical_tolerance(self):
        """A matrix that is the identity up to floating-point noise
        should still register as the identity."""
        noisy_identity = np.eye(4) + 1e-10
        assert u.is_identity(noisy_identity)
        assert not u.is_identity(np.eye(4) + 1e-3)

class TestDimensionHelpers:
    @pytest.mark.parametrize("n,expected", [(1, 2), (2, 4), (3, 8), (10, 1024)])
    def test_matrix_dimension(self, n, expected):
        assert u.matrix_dimension(n) == expected

    @pytest.mark.parametrize("dim,expected", [(2, 1), (4, 2), (8, 3), (1024, 10)])
    def test_num_qubits_from_dimension(self, dim, expected):
        assert u.num_qubits_from_dimension(dim) == expected

    def test_round_trip(self):
        for n in range(1, 12):
            assert u.num_qubits_from_dimension(u.matrix_dimension(n)) == n

    def test_matrix_dimension_rejects_invalid(self):
        with pytest.raises(ValueError):
            u.matrix_dimension(0)

    def test_num_qubits_from_dimension_rejects_non_power_of_two(self):
        with pytest.raises(ValueError):
            u.num_qubits_from_dimension(7)

    def test_num_qubits_from_dimension_rejects_zero(self):
        with pytest.raises(ValueError):
            u.num_qubits_from_dimension(0)

class TestTensorProductMultiArray:
    def test_two_argument_backward_compatibility_positional(self):
        a = np.array([1, 0], dtype=complex)
        b = np.array([0, 1], dtype=complex)
        assert np.allclose(u.tensor_product(a, b), [0, 1, 0, 0])

    def test_two_argument_backward_compatibility_keyword(self):
        """Existing call sites using the original keyword names
        (vector_a=, vector_b=) must continue to work unchanged."""
        a = np.array([1, 0], dtype=complex)
        b = np.array([0, 1], dtype=complex)
        assert np.allclose(u.tensor_product(vector_a=a, vector_b=b), [0, 1, 0, 0])

    def test_three_array_product_matches_manual_kron(self):
        a = np.array([1, 0], dtype=complex)
        b = np.array([0, 1], dtype=complex)
        c = np.array([1, 1], dtype=complex) / np.sqrt(2)
        result = u.tensor_product(a, b, c)
        expected = np.kron(np.kron(a, b), c)
        assert np.allclose(result, expected)

    def test_many_array_product(self):
        vectors = [np.array([1, 0], dtype=complex) for _ in range(5)]
        result = u.tensor_product(*vectors)
        assert result.shape[0] == 2 ** 5
        assert np.isclose(result[0], 1.0)

    def test_works_on_matrices_not_just_vectors(self, pauli_x, hadamard):
        result = u.tensor_product(pauli_x, hadamard)
        expected = np.kron(pauli_x, hadamard)
        assert np.allclose(result, expected)
        assert result.shape == (4, 4)

class TestBinaryHelpers:
    @pytest.mark.parametrize(
        "index,num_qubits,expected",
        [(0, 3, "000"), (5, 4, "0101"), (7, 3, "111"), (1, 1, "1")],
    )
    def test_binary_string(self, index, num_qubits, expected):
        assert u.binary_string(index, num_qubits) == expected

    def test_binary_string_matches_basis_label(self):
        assert u.binary_string(5, 4) == u.basis_label(5, 4)

    @pytest.mark.parametrize(
        "bitstring,expected", [("000", 0), ("0101", 5), ("111", 7), ("1", 1)]
    )
    def test_binary_index(self, bitstring, expected):
        assert u.binary_index(bitstring) == expected

    def test_round_trip(self):
        for index in range(16):
            bitstring = u.binary_string(index, 4)
            assert u.binary_index(bitstring) == index

    def test_binary_index_rejects_empty(self):
        with pytest.raises(ValueError):
            u.binary_index("")

    def test_binary_index_rejects_invalid_characters(self):
        with pytest.raises(ValueError):
            u.binary_index("012")

    def test_binary_string_rejects_negative_index(self):
        with pytest.raises(ValueError):
            u.binary_string(-1, 3)

    def test_binary_string_rejects_invalid_num_qubits(self):
        with pytest.raises(ValueError):
            u.binary_string(0, 0)

class TestProbabilityDistribution:
    def test_basic_two_qubit_distribution(self):
        vector = np.array([1, 0, 0, 1], dtype=complex)
        dist = u.probability_distribution(vector)
        assert list(dist.keys()) == ["|00>", "|01>", "|10>", "|11>"]
        assert dist["|00>"] == pytest.approx(0.5)
        assert dist["|11>"] == pytest.approx(0.5)
        assert dist["|01>"] == pytest.approx(0.0)

    def test_is_ordered_dict_by_ascending_index(self):
        from collections import OrderedDict
        vector = np.array([1, 1, 1, 1], dtype=complex)
        dist = u.probability_distribution(vector)
        assert isinstance(dist, OrderedDict)
        assert list(dist.keys()) == ["|00>", "|01>", "|10>", "|11>"]

    def test_sums_to_one(self):
        vector = np.array([1, 2, 3, 4], dtype=complex)
        dist = u.probability_distribution(vector)
        assert sum(dist.values()) == pytest.approx(1.0)

    def test_auto_normalizes_unnormalized_input(self):
        dist = u.probability_distribution(np.array([3, 4], dtype=complex))
        assert dist["|0>"] == pytest.approx(0.36)
        assert dist["|1>"] == pytest.approx(0.64)

    def test_single_qubit(self):
        dist = u.probability_distribution(np.array([1, 0], dtype=complex))
        assert dist == {"|0>": pytest.approx(1.0), "|1>": pytest.approx(0.0)}

    def test_rejects_empty_vector(self):
        with pytest.raises(ValueError):
            u.probability_distribution(np.array([], dtype=complex))

    def test_rejects_non_power_of_two_length(self):
        with pytest.raises(ValueError):
            u.probability_distribution(np.array([1, 0, 0], dtype=complex))

    def test_large_register(self):
        vector = u.random_state(10)  # 1024-dim
        dist = u.probability_distribution(vector)
        assert len(dist) == 1024
        assert sum(dist.values()) == pytest.approx(1.0)

    def test_with_random_states(self):
        for n in range(1, 6):
            vector = u.random_state(n, seed=n)
            dist = u.probability_distribution(vector)
            assert len(dist) == 2 ** n
            assert sum(dist.values()) == pytest.approx(1.0, abs=1e-9)
            assert all(p >= -1e-12 for p in dist.values())

class TestValidateProbabilityDistribution:
    def test_valid_distribution_does_not_raise(self):
        u.validate_probability_distribution([0.5, 0.5])
        u.validate_probability_distribution([1.0, 0.0, 0.0])

    def test_rejects_bad_sum(self):
        with pytest.raises(ValueError):
            u.validate_probability_distribution([0.5, 0.6])

    def test_rejects_negative_values(self):
        with pytest.raises(ValueError):
            u.validate_probability_distribution([-0.1, 1.1])

    def test_rejects_empty(self):
        with pytest.raises(ValueError):
            u.validate_probability_distribution([])

    def test_rejects_nan(self):
        with pytest.raises(ValueError):
            u.validate_probability_distribution([float("nan"), 1.0])

    def test_rejects_infinite(self):
        with pytest.raises(ValueError):
            u.validate_probability_distribution([float("inf"), -float("inf")])

    def test_numerical_tolerance_accepts_small_float_error(self):
        # Sum is 0.9999999 -- within the default 1e-6 tolerance.
        u.validate_probability_distribution([0.3333333, 0.3333333, 0.3333333])

    def test_tolerance_parameter_is_respected(self):
        with pytest.raises(ValueError):
            u.validate_probability_distribution([0.99, 0.0], tol=1e-6)
        # Same input passes with a looser tolerance.
        u.validate_probability_distribution([0.99, 0.0], tol=0.02)

class TestValidateStateVector:
    def test_valid_state_does_not_raise(self):
        u.validate_state_vector(np.array([1, 0], dtype=complex))
        u.validate_state_vector(np.array([0.6, 0.8], dtype=complex))

    def test_rejects_unnormalized(self):
        with pytest.raises(ValueError):
            u.validate_state_vector(np.array([1, 1], dtype=complex))

    def test_rejects_non_power_of_two_length(self):
        with pytest.raises(ValueError):
            u.validate_state_vector(np.array([1, 0, 0], dtype=complex))

    def test_rejects_empty(self):
        with pytest.raises(ValueError):
            u.validate_state_vector(np.array([], dtype=complex))

    def test_rejects_non_1d(self):
        with pytest.raises(ValueError):
            u.validate_state_vector(np.eye(2, dtype=complex))

    def test_rejects_nan(self):
        with pytest.raises(ValueError):
            u.validate_state_vector(np.array([float("nan"), 0], dtype=complex))

    def test_rejects_infinite(self):
        with pytest.raises(ValueError):
            u.validate_state_vector(np.array([float("inf"), 0], dtype=complex))

    def test_accepts_random_states_at_various_sizes(self):
        for n in range(1, 8):
            u.validate_state_vector(u.random_state(n, seed=n))

class TestEntropy:
    def test_deterministic_outcome_has_zero_entropy(self):
        assert u.entropy([1.0, 0.0]) == 0.0

    def test_fair_coin_has_one_bit_of_entropy(self):
        assert u.entropy([0.5, 0.5]) == pytest.approx(1.0)

    def test_uniform_four_outcomes_has_two_bits(self):
        assert u.entropy([0.25, 0.25, 0.25, 0.25]) == pytest.approx(2.0)

    def test_ignores_zero_probabilities_without_nan(self):
        # 0 * log2(0) must contribute 0, not NaN.
        result = u.entropy([1.0, 0.0, 0.0, 0.0])
        assert not np.isnan(result)
        assert result == 0.0

    def test_entropy_of_invalid_distribution_raises(self):
        with pytest.raises(ValueError):
            u.entropy([0.5, 0.6])

    def test_entropy_is_bounded_by_log2_n(self):
        n = 8
        uniform = [1.0 / n] * n
        assert u.entropy(uniform) == pytest.approx(np.log2(n))

    def test_entropy_with_random_state_probabilities(self):
        for n in range(1, 6):
            vector = u.random_state(n, seed=n)
            probabilities = list(u.probability_distribution(vector).values())
            h = u.entropy(probabilities)
            assert 0.0 - 1e-9 <= h <= n + 1e-9

class TestFormatComplex:
    def test_real_only(self):
        assert u.format_complex(0.70710678) == "0.707"

    def test_imaginary_only(self):
        assert u.format_complex(0.70710678j) == "0.707j"

    def test_mixed_complex(self):
        assert u.format_complex(0.70710678 + 0.70710678j) == "0.707+0.707j"

    def test_negative_real_with_positive_imaginary(self):
        assert u.format_complex(-0.5 + 0.25j) == "-0.5+0.25j"

    def test_negative_imaginary(self):
        assert u.format_complex(0.5 - 0.25j) == "0.5-0.25j"

    def test_precision_parameter(self):
        assert u.format_complex(0.123456, precision=2) == "0.12"
        assert u.format_complex(0.123456, precision=5) == "0.12346"

    def test_zero(self):
        assert u.format_complex(0.0) == "0.0"

    def test_accepts_plain_real_number(self):
        assert u.format_complex(1.5) == "1.5"

class TestPrettyMatrix:
    def test_returns_string_with_correct_number_of_rows(self, hadamard):
        result = u.pretty_matrix(hadamard)
        assert isinstance(result, str)
        assert len(result.splitlines()) == 2

    def test_1d_vector_input(self):
        result = u.pretty_matrix(np.array([1, 0, 0, 1], dtype=complex))
        assert len(result.splitlines()) == 1

    def test_rejects_3d_input(self):
        with pytest.raises(ValueError):
            u.pretty_matrix(np.zeros((2, 2, 2)))

    def test_empty_matrix(self):
        assert u.pretty_matrix(np.zeros((0, 0))) == "[]"

    def test_large_matrix_does_not_raise(self):
        big = u.identity(6)  # 64 x 64
        result = u.pretty_matrix(big)
        assert len(result.splitlines()) == 64

class TestProjector:
    def test_basis_state_projector(self):
        result = u.projector(np.array([1, 0], dtype=complex))
        assert np.allclose(result, [[1, 0], [0, 0]])

    def test_auto_normalizes(self):
        result = u.projector(np.array([3, 4], dtype=complex))
        assert np.allclose(result, [[0.36, 0.48], [0.48, 0.64]])

    def test_trace_is_one(self):
        result = u.projector(np.array([1, 1, 1, 1], dtype=complex))
        assert np.trace(result).real == pytest.approx(1.0)

    def test_is_hermitian(self):
        result = u.projector(np.array([1, 1j], dtype=complex))
        assert u.is_hermitian(result)

    def test_is_idempotent(self):
        """A projector P must satisfy P @ P == P."""
        result = u.projector(np.array([1, 1], dtype=complex))
        assert np.allclose(result @ result, result)

    def test_rejects_empty_vector(self):
        with pytest.raises(ValueError):
            u.projector(np.array([], dtype=complex))

    def test_rejects_zero_vector(self):
        with pytest.raises(ValueError):
            u.projector(np.array([0, 0], dtype=complex))

    def test_with_random_states(self):
        for n in range(1, 5):
            vector = u.random_state(n, seed=n)
            result = u.projector(vector)
            assert result.shape == (2 ** n, 2 ** n)
            assert np.trace(result).real == pytest.approx(1.0)

class TestBackwardCompatibility:
    """Guards against accidental behavior changes to the 11 pre-existing
    (v1.1.0) functions while this revision's refactors were made."""

    def test_ket_notation_unchanged(self):
        vector = np.array([0.7071, 0, 0, 0.7071], dtype=complex)
        assert u.ket_notation(vector, 2) == "0.707|00> + 0.707|11>"

    def test_format_amplitude_matches_format_complex_plus_parens(self):
        """_format_amplitude now delegates to format_complex internally;
        verify the externally-visible output is unchanged."""
        mixed = complex(0.5, 0.25)
        assert u.ket_notation(np.array([mixed, 0], dtype=complex), 1) == (
            "(0.5+0.25j)|0>"
        )

    def test_complex_to_dict_round_trip(self):
        value = complex(0.6, -0.8)
        assert u.dict_to_complex(u.complex_to_dict(value)) == value

    def test_normalize_and_is_normalized(self):
        vector = u.normalize(np.array([3, 4], dtype=complex))
        assert u.is_normalized(vector)

    def test_random_state_is_normalized(self):
        for n in range(1, 6):
            assert u.is_normalized(u.random_state(n, seed=n))
