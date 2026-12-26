"""statevector.py
Defines the StateVector class, representing the full quantum state of an n-qubit register.
"""
from typing import List, Sequence
import numpy as np
from simulator.qubit import Qubit
from simulator.utils import (
    complex_to_dict,
    dict_to_complex,
    is_normalized,
    is_unitary,
    ket_notation,
    normalize,
    tensor_product,
    validate_target_qubits,
)

class StateVector:
    """Represents the full quantum state of an n-qubit register """

    def __init__(self, num_qubits: int):
       """Initialize an n-qubit register in the |00...0> ground state."""
       if not isinstance(num_qubits, int) or num_qubits < 1:
           raise ValueError("num_qubits must be a positive integer (>= 1).")
       if num_qubits > 4:
           raise ValueError("QSimulon currently supports a maximum of 4 qubits.")
       
       self._num_qubits = num_qubits
       dimension = 2 ** num_qubits

       amplitudes = np.zeros(dimension, dtype=complex)
       amplitudes[0] = 1.0  # initialize to |00...0> ground state
       self._amplitudes = amplitudes

    # Alternative constructors
    @classmethod
    def from_qubits(cls, qubits: List[Qubit]) -> "StateVector":
        """create a multi-qubit StateVector from a list of independent qubits"""
        if not qubits:
            raise ValueError("At least one qubit is required.")

        combined_vector = qubits[0].state_vector
        for qubit in qubits[1:]:
            combined_vector = tensor_product(combined_vector, qubit.state_vector)

        state = cls(len(qubits))
        state._amplitudes = normalize(combined_vector)
        return state

    @classmethod
    def from_amplitudes(cls, amplitudes: Sequence[complex]) -> "StateVector":
        """create a StateVector directly from given amplitude sequence."""
        amplitudes = np.asarray(amplitudes, dtype=complex)
        dimension = amplitudes.shape[0]
        num_qubits = int(np.log2(dimension)) if dimension > 0 else 0

        if dimension < 2 or 2 ** num_qubits != dimension:
            raise ValueError(
                f"Amplitude vector length {dimension} is not a power of 2."
            )

        state = cls(num_qubits)
        state._amplitudes = normalize(amplitudes)
        return state

    # Properties
    @property
    def num_qubits(self) -> int:
        """return the Number of qubits represented by this state vector."""
        return self._num_qubits

    @property
    def amplitudes(self) -> np.ndarray:
        """Return a copy of the  amplitude array."""
        return self._amplitudes.copy()

    @property
    def dimension(self) -> int:
        """return the Dimension of the Hilbert space"""
        return self._amplitudes.shape[0]

    # Quantum operations / checks
    def probabilities(self) -> np.ndarray:
        """ Return the measurement probability """
        return np.abs(self._amplitudes) ** 2

    def normalize(self) -> None:
        """Re-normalize the state vector in place."""
        self._amplitudes = normalize(self._amplitudes)

    def is_normalized(self) -> bool:
        """Verify that the state is normalizeds"""
        return is_normalized(self._amplitudes)

    # Gate application (Layer 0 hook for the future Gate Engine)
    def apply_unitary(
        self,
        matrix: np.ndarray,
        target_qubits: Sequence[int],
        *,
        validate: bool = True,
    ) -> None:
        """Apply an arbitrary k-qubit unitary matrix to the target qubits"""
        k = len(target_qubits)
        expected_dim = 2 ** k
        matrix = np.asarray(matrix, dtype=complex)

        if matrix.shape != (expected_dim, expected_dim):
            raise ValueError(
                f"Gate matrix shape {matrix.shape} does not match "
                f"2^{k} x 2^{k} = ({expected_dim}, {expected_dim}) for "
                f"{k} target qubit(s)."
            )

        validate_target_qubits(target_qubits, self._num_qubits)

        if validate and not is_unitary(matrix):
            raise ValueError(
                "Gate matrix is not unitary (U^dagger U != I); refusing "
                "to apply a non-physical operation. Pass validate=False "
                "to override (not recommended outside of trusted Gate "
                "Engine code)."
            )

        n = self._num_qubits
        target_qubits = list(target_qubits)

        state_tensor = self._amplitudes.reshape([2] * n)
        gate_tensor = matrix.reshape([2] * k + [2] * k)

        # apply the gate to the target qubits
        contracted = np.tensordot(
            gate_tensor, state_tensor, axes=(list(range(k, 2 * k)), target_qubits)
        )

        # Restore the og qnbit order
        remaining_axes = [axis for axis in range(n) if axis not in target_qubits]
        current_axis_origin = target_qubits + remaining_axes
        restore_permutation = list(np.argsort(current_axis_origin))

        result_tensor = np.transpose(contracted, axes=restore_permutation)
        self._amplitudes = result_tensor.reshape(self.dimension)

    # Composition
    def tensor(self, other: "StateVector") -> "StateVector":
        """Combine this state vectors using the  tensor(Kronecker) product."""
        if not isinstance(other, StateVector):
            raise TypeError(f"Expected a StateVector, got {type(other).__name__}.")

        combined_amplitudes = tensor_product(self._amplitudes, other._amplitudes)
        combined = StateVector(self._num_qubits + other._num_qubits)
        combined._amplitudes = normalize(combined_amplitudes)
        return combined

    # Visualization / analysis hooks
    def marginal_probabilities(self, qubit_index: int) -> np.ndarray:
        """returns the marginal probabilities of a qubit"""
        if not 0 <= qubit_index < self._num_qubits:
            raise ValueError(
                f"qubit_index must be in [0, {self._num_qubits}), "
                f"got {qubit_index}."
            )

        probabilities = self.probabilities()
        bit_shift = self._num_qubits - 1 - qubit_index
        basis_indices = np.arange(self.dimension)
        bit_values = (basis_indices >> bit_shift) & 1

        p0 = float(probabilities[bit_values == 0].sum())
        p1 = float(probabilities[bit_values == 1].sum())
        return np.array([p0, p1])

    def reduced_density_matrix(self, qubit_index: int) -> np.ndarray:
        """return the reduced density matrix of a qubit """
        n = self._num_qubits
        if not 0 <= qubit_index < n:
            raise ValueError(f"qubit_index must be in [0, {n}), got {qubit_index}.")

        state_tensor = self._amplitudes.reshape([2] * n)

        #build the einsum expression for the partial trace
        other_letters = [
            chr(ord("a") + axis) for axis in range(n) if axis != qubit_index
        ]

        ket_subscript = list(other_letters)
        ket_subscript.insert(qubit_index, "I")
        bra_subscript = list(other_letters)
        bra_subscript.insert(qubit_index, "J")

        einsum_expr = f"{''.join(ket_subscript)},{''.join(bra_subscript)}->IJ"
        return np.einsum(einsum_expr, state_tensor, np.conj(state_tensor))

    def subsystem_purity(self, qubit_index: int) -> float:
        """return the purity of a qubit's reduced state"""
        rho = self.reduced_density_matrix(qubit_index)
        return float(np.real(np.trace(rho @ rho)))

    def density_matrix(self) -> np.ndarray:
        """return the density matrix of the state"""
        return np.outer(self._amplitudes, np.conj(self._amplitudes))

    def fidelity(self, other: "StateVector") -> float:
        """Compute the quantum state fidelity with another statevector."""
        if not isinstance(other, StateVector):
            raise TypeError(f"Expected a StateVector, got {type(other).__name__}.")
        if other.dimension != self.dimension:
            raise ValueError(
                f"Dimension mismatch: {self.dimension} vs {other.dimension}. "
                "Fidelity requires both states to live in the same Hilbert space."
            )
        overlap = np.vdot(self._amplitudes, other._amplitudes)
        return float(np.abs(overlap) ** 2)

    # Copying
    def copy(self) -> "StateVector":
        """return a independent deep copy of this state vector."""
        clone = StateVector(self._num_qubits)
        clone._amplitudes = self._amplitudes.copy()
        return clone

    # Serialization (Backend API / frontend interop)
    def to_dict(self) -> dict[str, object]:
        """convert the state vector into a JSON-serializable dictionary."""
        return {
            "num_qubits": self._num_qubits,
            "amplitudes": [complex_to_dict(c) for c in self._amplitudes],
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "StateVector":
        """create a StateVector from serialized data"""
        num_qubits = int(data["num_qubits"])
        raw_amplitudes = data["amplitudes"]
        amplitudes = np.array(
            [dict_to_complex(c) for c in raw_amplitudes], dtype=complex
        )

        expected_dimension = 2 ** num_qubits
        if amplitudes.shape[0] != expected_dimension:
            raise ValueError(
                f"'amplitudes' has length {amplitudes.shape[0]}, expected "
                f"2^{num_qubits} = {expected_dimension}."
            )

        state = cls(num_qubits)
        state._amplitudes = normalize(amplitudes)
        return state
    
    # Display
    def to_ket_notation(self, precision: int = 3) -> str:
        """Return the state in Dirac ket notation."""
        return ket_notation(self._amplitudes, self._num_qubits, precision)

    def display(self) -> None:
        """Display the state information."""
        print(
            f"State vector ({self._num_qubits} qubit(s), "
            f"dimension {self.dimension}):"
        )
        print(self._amplitudes)
        print(f"Ket notation : {self.to_ket_notation()}")
        print(f"Normalized?  : {self.is_normalized()}")

    def __repr__(self) -> str:
        return f"StateVector({self.to_ket_notation()})"

    def __len__(self) -> int:
        """Return the Hilbert space dimension."""
        return self.dimension

    def __getitem__(self, index: int) -> complex:
        """Return the amplitude at a given computational basis index."""
        return complex(self._amplitudes[index])

    def __eq__(self, other) -> bool:
        # mutable object are intentionally left unhashable.
        if not isinstance(other, StateVector):
            return NotImplemented
        return self._num_qubits == other._num_qubits and np.allclose(
            self._amplitudes, other._amplitudes
        )
