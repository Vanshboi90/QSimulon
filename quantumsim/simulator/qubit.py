"""
qubit.py
Defines the Qubit class for representing and manipulating a single quantum bit.
"""
from numbers import Number

import numpy as np

from simulator.utils import (
    complex_to_dict,
    dict_to_complex,
    is_normalized,
    is_unitary,
    ket_notation,
    normalize,
)


class Qubit:
    """Represents a single qubit with a normalized state vector."""

    def __init__(self, alpha: complex = 1, beta: complex = 0):
        """
        Initialize a qubit with the given amplitudes.
        """
        self._validate_amplitudes(alpha, beta)

        # normalize the state vector
        raw_vector = np.array([alpha, beta], dtype=complex)
        self._state = normalize(raw_vector)

    # Factory methods for standard basis states
    @classmethod
    def zero(cls) -> "Qubit":
        """Create a qubit initialized to the |0> basis state."""
        return cls(alpha=1, beta=0)

    @classmethod
    def one(cls) -> "Qubit":
        """Create a qubit initialized to the |1> basis state."""
        return cls(alpha=0, beta=1)

    # Validation

    @staticmethod
    def _validate_amplitudes(alpha: complex, beta: complex) -> None:
        """
        Validate the input amplitudes.
        """
        for name, value in (("alpha", alpha), ("beta", beta)):
            if not isinstance(value, Number):
                raise TypeError(
                    f"Amplitude '{name}' must be a real or complex "
                    f"number, got {type(value).__name__}."
                )
            if not np.isfinite(complex(value)):
                raise ValueError(
                    f"Amplitude '{name}' must be finite, got {value}."
                )

        if np.isclose(alpha, 0) and np.isclose(beta, 0):
            raise ValueError(
                "Amplitudes alpha and beta cannot both be zero "
                "(this is a zero-norm vector, not a valid quantum state)."
            )

    # State access
    @property
    def state_vector(self) -> np.ndarray:
        """Return a copy of the statevector."""
        return self._state.copy()

    @property
    def alpha(self) -> complex:
        """Amplitude of the |0> component."""
        return self._state[0]

    @property
    def beta(self) -> complex:
        """Amplitude of the |1> component."""
        return self._state[1]

    # Quantum operations / checks

    def probabilities(self) -> np.ndarray:
        """
        Return the measurement probability distribution [P(0), P(1)]
        using the Born rule: P(i) = |amplitude_i|^2.
        """
        return np.abs(self._state) ** 2

    def is_normalized(self) -> bool:
        """check whether the state is normalized"""
        return is_normalized(self._state)

    def normalize(self) -> None:
        """Re-normalize the qubit's state vector"""
        self._state = normalize(self._state)

    # Gate application 
   
    def apply_gate(self, matrix: np.ndarray, *, validate: bool = True) -> None:
        """Apply a single-qubit unitary gate to this qubit's state"""
        matrix = np.asarray(matrix, dtype=complex)
        if matrix.shape != (2, 2):
            raise ValueError(
                f"Single-qubit gate matrix must have shape (2, 2), "
                f"got {matrix.shape}."
            )
        if validate and not is_unitary(matrix):
            raise ValueError(
                "Gate matrix is not unitary (U^dagger U != I); refusing "
                "to apply a non-physical operation. Pass validate=False "
                "to override (not recommended outside of trusted Gate "
                "Engine code)."
            )

        self._state = matrix @ self._state

        # Visualization / analysis hooks

    def bloch_vector(self) -> np.ndarray:
        """ Return the Bloch sphere coordinates (x, y, z) of the qubit."""
        alpha, beta = self.alpha, self.beta
        cross_term = alpha * np.conj(beta)
        x = 2.0 * cross_term.real
        y = 2.0 * cross_term.imag
        z = float(np.abs(alpha) ** 2 - np.abs(beta) ** 2)
        return np.array([x, y, z], dtype=float)

    def density_matrix(self) -> np.ndarray:
        """Return the qubit's density matrix."""
        return np.outer(self._state, np.conj(self._state))

    def fidelity(self, other: "Qubit") -> float:
        """Compute the fidelity with another qubit."""
        if not isinstance(other, Qubit):
            raise TypeError(f"Expected a Qubit, got {type(other).__name__}.")
        overlap = np.vdot(self._state, other._state)  # innner product
        return float(np.abs(overlap) ** 2)

    # Copying
    
    def copy(self) -> "Qubit":
        """Create an independent deep copy of this qubit.
        Returns
        Qubit A new Qubit with an identical, independently-owned statevector."""
        clone = Qubit()  # default |0> state; create a new qubit instance
        clone._state = self._state.copy()
        return clone

    # Serialization (Backend API / frontend interop)

    def to_dict(self) -> dict[str, dict[str, float]]:
        """Serialize this qubit into a JSON-safe dictionary."""
        return {
            "alpha": complex_to_dict(self.alpha),
            "beta": complex_to_dict(self.beta),
        }

    @classmethod
    def from_dict(cls, data: dict[str, dict[str, float]]) -> "Qubit":
        """Reconstruct a Qubit from a serialized dictionary produced by `to_dict`."""
        alpha = dict_to_complex(data["alpha"])
        beta = dict_to_complex(data["beta"])
        return cls(alpha=alpha, beta=beta)

    # Display
   
    def to_ket_notation(self) -> str:
        """Return the qubit's state in Dirac ket notation"""
        return ket_notation(self._state, num_qubits=1)

    def __repr__(self) -> str:
        return f"Qubit({self.to_ket_notation()})"

    def __eq__(self, other) -> bool:
        if not isinstance(other, Qubit):
            return NotImplemented
        return np.allclose(self._state, other._state)
