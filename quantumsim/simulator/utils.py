"""
utils.py
utility functions for quantum state operations and validation.
"""
from typing import Sequence
import numpy as np

def normalize(vector: np.ndarray) -> np.ndarray:
    """Normalize a complex state vector"""
    vector = np.asarray(vector, dtype=complex)
    norm = np.linalg.norm(vector)

    if np.isclose(norm, 0.0):
        raise ValueError(
            "Cannot normalize a zero vector (all amplitudes are zero)."
        )

    return vector / norm

def is_normalized(vector: np.ndarray, tol: float = 1e-8) -> bool:
    """Check whether a state vector satisfies the Born-rule normalization condition. """
    vector = np.asarray(vector, dtype=complex)
    total_probability = np.sum(np.abs(vector) ** 2)
    return bool(np.isclose(total_probability, 1.0, atol=tol))

# Dimension and index validation

def is_power_of_two(n: int) -> bool:
    """Check whether a positive integer is an exact power of two. """
    return isinstance(n, int) and n > 0 and (n & (n - 1)) == 0

def validate_target_qubits(target_qubits: Sequence[int], num_qubits: int) -> None:
    """Validate a sequence of target qubit indices """
    if not target_qubits:
        raise ValueError("target_qubits must contain at least one index.")

    seen: set[int] = set()
    for index in target_qubits:
        if not isinstance(index, (int, np.integer)):
            raise TypeError(
                f"Qubit index must be an integer, got {type(index).__name__}."
            )
        if not 0 <= index < num_qubits:
            raise ValueError(
                f"Qubit index {index} out of range for a {num_qubits}-qubit "
                f"register (valid range: 0 to {num_qubits - 1})."
            )
        if index in seen:
            raise ValueError(f"Duplicate qubit index {index} in target_qubits.")
        seen.add(int(index))

def is_unitary(matrix: np.ndarray, tol: float = 1e-8) -> bool:
    """
    Check whether a matrix is unitarity"""
    matrix = np.asarray(matrix, dtype=complex)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        return False

    identity = np.eye(matrix.shape[0], dtype=complex)
    product = matrix.conj().T @ matrix
    return bool(np.allclose(product, identity, atol=tol))

def tensor_product(*arrays, vector_a=None, vector_b=None) -> np.ndarray:
    """Return the tensor (Kronecker) product of two or more arrays.

    Supports the original two-argument call style (positional or via the
    ``vector_a=``/``vector_b=`` keywords) for backward compatibility, as
    well as three or more arrays passed positionally.
    """
    if vector_a is not None or vector_b is not None:
        if arrays:
            raise TypeError(
                "Cannot mix positional arrays with vector_a/vector_b keyword arguments."
            )
        if vector_a is None or vector_b is None:
            raise TypeError("Both vector_a and vector_b must be provided together.")
        arrays = (vector_a, vector_b)

    if len(arrays) < 2:
        raise ValueError("tensor_product requires at least two arrays.")

    result = np.asarray(arrays[0], dtype=complex)
    for array in arrays[1:]:
        result = np.kron(result, np.asarray(array, dtype=complex))
    return result

# Random state generation

def random_state(num_qubits: int, seed: int | None = None) -> np.ndarray:
    """Generate a random, normalized quantum state """
    if not isinstance(num_qubits, int) or num_qubits < 1:
        raise ValueError("num_qubits must be a positive integer (>= 1).")

    rng = np.random.default_rng(seed)
    dimension = 2 ** num_qubits
    real_part = rng.standard_normal(dimension)
    imag_part = rng.standard_normal(dimension)
    raw_vector = real_part + 1j * imag_part
    return normalize(raw_vector)

def basis_label(index: int, num_qubits: int) -> str:
    """return the binary label for a basis state."""
    return format(index, f"0{num_qubits}b")

def ket_notation(vector: Sequence[complex], num_qubits: int, precision: int = 3) -> str:
    """Convert a state vector into human-readable Dirac ket notation."""
    vector = np.asarray(vector, dtype=complex)
    expected_dimension = 2 ** num_qubits

    if vector.shape[0] != expected_dimension:
        raise ValueError(
            f"Vector length {vector.shape[0]} does not match "
            f"2^{num_qubits} = {expected_dimension}."
        )

    terms = []
    for index, amplitude in enumerate(vector):
        # Skip near-zero amplitudes
        if np.isclose(amplitude, 0, atol=10 ** (-precision)):
            continue

        binary_label = basis_label(index, num_qubits)
        amplitude_str = _format_amplitude(amplitude, precision)
        terms.append(f"{amplitude_str}|{binary_label}>")

    if not terms:
        return "0"

    expression = " + ".join(terms)
    # improve output formatting
    return expression.replace("+ -", "- ")

def _format_amplitude(amplitude: complex, precision: int) -> str:
    """Format a single complex amplitude for display."""
    real_part = round(amplitude.real, precision)
    imag_part = round(amplitude.imag, precision)
    tol = 10 ** (-precision)

    if np.isclose(imag_part, 0.0, atol=tol):
        return f"{real_part}"
    if np.isclose(real_part, 0.0, atol=tol):
        return f"{imag_part}j"

    sign = "+" if imag_part >= 0 else "-"
    return f"({real_part}{sign}{abs(imag_part)}j)"

# JSON-safe complex number serialization
def complex_to_dict(value: complex) -> dict[str, float]:
    """Convert a complex number into a JSON-serializable dictionary."""
    value = complex(value)
    return {"re": float(value.real), "im": float(value.imag)}

def dict_to_complex(data: dict[str, float]) -> complex:
    """convert a dictionary to a complex number"""
    return complex(data["re"], data["im"])


# Binary label helpers

def binary_string(index: int, num_qubits: int) -> str:
    """Return the binary string label for a basis state index."""
    if not isinstance(num_qubits, int) or num_qubits < 1:
        raise ValueError("num_qubits must be a positive integer (>= 1).")
    if not isinstance(index, (int, np.integer)) or index < 0:
        raise ValueError("index must be a non-negative integer.")
    if index >= 2 ** num_qubits:
        raise ValueError(
            f"index {index} is out of range for a {num_qubits}-qubit register."
        )
    return basis_label(index, num_qubits)


def binary_index(binary: str) -> int:
    """Convert a binary string label (e.g. '101') back into its basis index."""
    if not binary or any(bit not in "01" for bit in binary):
        raise ValueError(f"'{binary}' is not a valid binary string.")
    return int(binary, 2)


# Matrix construction / dimension helpers

def identity(num_qubits: int) -> np.ndarray:
    """Return the identity matrix for an n-qubit register (shape 2^n x 2^n)."""
    if not isinstance(num_qubits, int) or num_qubits < 1:
        raise ValueError("num_qubits must be a positive integer (>= 1).")
    dimension = 2 ** num_qubits
    return np.eye(dimension, dtype=complex)


def matrix_dimension(num_qubits: int) -> int:
    """Return the Hilbert space dimension (2^n) for an n-qubit register."""
    if not isinstance(num_qubits, int) or num_qubits < 1:
        raise ValueError("num_qubits must be a positive integer (>= 1).")
    return 2 ** num_qubits


def num_qubits_from_dimension(dimension: int) -> int:
    """Return the number of qubits corresponding to a Hilbert space dimension."""
    if not is_power_of_two(dimension):
        raise ValueError(
            f"Dimension {dimension} is not a power of 2; cannot infer qubit count."
        )
    return int(np.log2(dimension))


def dagger(matrix: np.ndarray) -> np.ndarray:
    """Return the conjugate transpose (Hermitian adjoint) of a 2D matrix."""
    matrix = np.asarray(matrix, dtype=complex)
    if matrix.ndim != 2:
        raise ValueError("dagger() requires a 2D matrix input.")
    return matrix.conj().T


def projector(vector: np.ndarray) -> np.ndarray:
    """Return the projector (outer product |psi><psi|) of a state vector.

    The input is automatically normalized before the projector is built.
    """
    vector = np.asarray(vector, dtype=complex)
    if vector.shape[0] == 0:
        raise ValueError("Cannot build a projector from an empty vector.")
    normalized = normalize(vector)
    return np.outer(normalized, np.conj(normalized))


# Matrix property checks

def is_square_matrix(matrix: np.ndarray) -> bool:
    """Check whether a matrix is 2D and square."""
    matrix = np.asarray(matrix)
    return matrix.ndim == 2 and matrix.shape[0] == matrix.shape[1]


def is_hermitian(matrix: np.ndarray, tol: float = 1e-8) -> bool:
    """Check whether a matrix is Hermitian (equal to its own conjugate transpose)."""
    matrix = np.asarray(matrix, dtype=complex)
    if not is_square_matrix(matrix):
        return False
    return bool(np.allclose(matrix, matrix.conj().T, atol=tol))


def is_identity(matrix: np.ndarray, tol: float = 1e-8) -> bool:
    """Check whether a matrix is (approximately) the identity matrix."""
    matrix = np.asarray(matrix, dtype=complex)
    if not is_square_matrix(matrix):
        return False
    reference = np.eye(matrix.shape[0], dtype=complex)
    return bool(np.allclose(matrix, reference, atol=tol))


# Probability / information-theoretic helpers

def probability_distribution(vector: np.ndarray):
    """Return an OrderedDict mapping ket labels (e.g. '|01>') to probabilities.

    The input vector is automatically normalized before computing
    probabilities via the Born rule.
    """
    from collections import OrderedDict

    vector = np.asarray(vector, dtype=complex)
    dimension = vector.shape[0]
    if dimension == 0 or not is_power_of_two(dimension):
        raise ValueError(
            f"Vector length {dimension} is not a positive power of 2."
        )

    num_qubits = int(np.log2(dimension))
    normalized = normalize(vector)
    probs = np.abs(normalized) ** 2

    result = OrderedDict()
    for index in range(dimension):
        label = basis_label(index, num_qubits)
        result[f"|{label}>"] = float(probs[index])
    return result


def validate_probability_distribution(
    probabilities: np.ndarray, tol: float = 1e-6
) -> None:
    """Validate that a distribution is finite, non-negative, and sums to 1."""
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.size == 0:
        raise ValueError("Probability distribution must not be empty.")
    if np.any(np.isnan(probabilities)):
        raise ValueError("Probability distribution contains NaN values.")
    if np.any(np.isinf(probabilities)):
        raise ValueError("Probability distribution contains infinite values.")
    if np.any(probabilities < -tol):
        raise ValueError("Probability distribution contains negative values.")
    total = float(np.sum(probabilities))
    if not np.isclose(total, 1.0, atol=tol):
        raise ValueError(f"Probability distribution must sum to 1, got {total}.")


def validate_state_vector(vector: np.ndarray, tol: float = 1e-6) -> None:
    """Validate that a vector is a properly normalized, finite quantum state."""
    vector = np.asarray(vector, dtype=complex)
    if vector.ndim != 1:
        raise ValueError("State vector must be one-dimensional.")
    if vector.shape[0] == 0:
        raise ValueError("State vector must not be empty.")
    if not is_power_of_two(vector.shape[0]):
        raise ValueError(
            f"State vector length {vector.shape[0]} is not a power of 2."
        )
    if np.any(np.isnan(vector)):
        raise ValueError("State vector contains NaN values.")
    if np.any(np.isinf(vector)):
        raise ValueError("State vector contains infinite values.")
    if not is_normalized(vector, tol=tol):
        raise ValueError("State vector is not normalized (sum of |amplitude|^2 != 1).")


def entropy(probabilities: np.ndarray, base: float = 2.0) -> float:
    """Compute the Shannon entropy of a probability distribution."""
    probabilities = np.asarray(probabilities, dtype=float)
    validate_probability_distribution(probabilities)
    nonzero = probabilities[probabilities > 0]
    if nonzero.size == 0:
        return 0.0
    return float(-np.sum(nonzero * (np.log(nonzero) / np.log(base))))


# Display helpers

def format_complex(value: complex, precision: int = 3) -> str:
    """Format a complex number for human-readable display (no parentheses)."""
    value = complex(value)
    real_part = round(value.real, precision)
    imag_part = round(value.imag, precision)
    tol = 10 ** (-precision)

    if np.isclose(imag_part, 0.0, atol=tol):
        return f"{real_part}"
    if np.isclose(real_part, 0.0, atol=tol):
        return f"{imag_part}j"

    sign = "+" if imag_part >= 0 else "-"
    return f"{real_part}{sign}{abs(imag_part)}j"


def pretty_matrix(matrix: np.ndarray, precision: int = 3) -> str:
    """Return a nicely formatted, human-readable string of a matrix or vector."""
    matrix = np.asarray(matrix, dtype=complex)

    if matrix.ndim > 2:
        raise ValueError("pretty_matrix only supports 1D or 2D arrays.")

    if matrix.ndim == 1:
        formatted = "  ".join(format_complex(v, precision) for v in matrix)
        return f"[{formatted}]"

    if matrix.size == 0:
        return "[]"

    rows = []
    for row in matrix:
        formatted_row = "  ".join(format_complex(v, precision) for v in row)
        rows.append(f"[{formatted_row}]")
    return "\n".join(rows)
