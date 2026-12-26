"""
QuantumSim Simulator Package

Core simulation package for QuantumSim.
This package provides the fundamental building blocks required for
quantum circuit simulation:
- Qubit
- StateVector
- Linear algebra utilities
These components form the foundation upon which the gate engine,
circuit builder, measurement system, visualization, AI modules,
and quantum algorithms are built.
"""
from __future__ import annotations

__version__: str = "1.2.0"
__author__: str = "QuantumSim Contributors"
__license__: str = "MIT"
__description__: str = (
    "Lightweight, NumPy-only quantum circuit simulator built from "
    "first-principles linear algebra."
)
__url__: str = "https://github.com/quantumsim/simulator"
__python_requires__: str = ">=3.12"


from simulator.qubit import Qubit
from simulator.statevector import StateVector
from simulator import utils
from simulator.utils import (
    basis_label,
    binary_index,
    binary_string,
    complex_to_dict,
    dagger,
    dict_to_complex,
    entropy,
    format_complex,
    identity,
    is_hermitian,
    is_identity,
    is_normalized,
    is_power_of_two,
    is_square_matrix,
    is_unitary,
    ket_notation,
    matrix_dimension,
    normalize,
    num_qubits_from_dimension,
    pretty_matrix,
    probability_distribution,
    projector,
    random_state,
    tensor_product,
    validate_probability_distribution,
    validate_state_vector,
    validate_target_qubits,
)


__all__: list[str] = [
    # --- core primitives ---
    "Qubit",
    "StateVector",
    "utils",
    # --- shared helper functions (re-exported from `utils`) ---
    "normalize",
    "is_normalized",
    "tensor_product",
    "ket_notation",
    "basis_label",
    "binary_string",
    "binary_index",
    "is_unitary",
    "is_hermitian",
    "is_identity",
    "is_square_matrix",
    "is_power_of_two",
    "validate_target_qubits",
    "validate_probability_distribution",
    "validate_state_vector",
    "random_state",
    "identity",
    "dagger",
    "projector",
    "probability_distribution",
    "entropy",
    "matrix_dimension",
    "num_qubits_from_dimension",
    "format_complex",
    "pretty_matrix",
    "complex_to_dict",
    "dict_to_complex",
    # --- package metadata ---
    "__version__",
    "__author__",
    "__license__",
    "__description__",
    "__url__",
    "__python_requires__",
]
