"""
example.py
Demonstration script for Module 1 of QuantumSim:
State Vector & Qubit Representation.
Run with:
    python example.py
"""

import numpy as np
from simulator.qubit import Qubit
from simulator.statevector import StateVector

def section(title: str) -> None:
    """Print a formatted section header for readable console output."""
    print("\n" + "=" * 64)
    print(title)
    print("=" * 64)

def demo_single_qubit() -> None:
    section("1. SINGLE QUBIT")

    q0 = Qubit.zero()
    print(f"|0> qubit          -> {q0.to_ket_notation()}")
    print(f"State vector       -> {q0.state_vector}")
    print(f"Probabilities      -> {q0.probabilities()}")

    q1 = Qubit.one()
    print(f"\n|1> qubit          -> {q1.to_ket_notation()}")
    print(f"State vector       -> {q1.state_vector}")

    # An unnormalized (alpha, beta) input is automatically renormalized
    # on construction -- this models the Born-rule requirement that
    # |alpha|^2 + |beta|^2 = 1.
    superposition = Qubit(alpha=1, beta=1)
    print("\nUnnormalized input (1, 1) auto-normalizes to:")
    print(f"  -> {superposition.to_ket_notation()}")
    print(f"  -> Is normalized? {superposition.is_normalized()}")
    print(f"  -> Probabilities : {superposition.probabilities()}")

def demo_two_qubits() -> None:
    section("2. TWO QUBITS")

    # Default |00> ground state of a 2-qubit register.
    ground_state = StateVector(2)
    print("Default 2-qubit register:")
    ground_state.display()

    # Combine two independent qubits via the tensor product:
    # |1> (x) |0> = |10>
    combined = StateVector.from_qubits([Qubit.one(), Qubit.zero()])
    print("\nCombining |1> and |0> via tensor product:")
    combined.display()

    # Build an equal superposition directly from raw amplitudes:
    # (|00> + |11>) / sqrt(2)
    equal_superposition = StateVector.from_amplitudes([1, 0, 0, 1])
    print("\nEqual superposition from raw amplitudes [1, 0, 0, 1]:")
    equal_superposition.display()

def demo_three_qubits() -> None:
    section("3. THREE QUBITS")

    ground_state = StateVector(3)
    print("Default 3-qubit register |000>:")
    ground_state.display()

    # Combine three independent qubits: |1> (x) |0> (x) |1> = |101>
    qubits = [Qubit.one(), Qubit.zero(), Qubit.one()]
    combined = StateVector.from_qubits(qubits)
    print("\nCombining |1>, |0>, |1> via tensor product:")
    combined.display()

    # A uniform superposition over all 8 basis states of a 3-qubit
    # register; each basis state should carry probability 1/8.
    uniform = StateVector.from_amplitudes(np.ones(8))
    print("\nUniform superposition over all 8 basis states:")
    uniform.display()
    print(
        f"Each probability ~= {uniform.probabilities()[0]:.4f} "
        f"(expected 1/8 = {1 / 8:.4f})"
    )

def main() -> None:
    demo_single_qubit()
    demo_two_qubits()
    demo_three_qubits()

    print("\n" + "=" * 64)
    print("Module 1 demonstration complete.")
    print("=" * 64)


if __name__ == "__main__":
    main()
