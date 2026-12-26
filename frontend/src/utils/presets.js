/**
 * presets.js
 * Curated preset quantum circuits for instant loading and demonstration.
 */

export const PRESET_CIRCUITS = [
  {
    id: 'bell_state',
    title: 'Bell State (|Φ⁺⟩)',
    category: 'Entanglement',
    description: 'Generates the maximally entangled 2-qubit Bell state (|00⟩ + |11⟩)/√2.',
    circuit: {
      schema_version: 1,
      num_qubits: 2,
      operations: [
        { gate_name: 'H', targets: [0], controls: [], theta: null, step: 0 },
        { gate_name: 'CNOT', targets: [1], controls: [0], theta: null, step: 1 },
      ],
    },
  },
  {
    id: 'ghz_state',
    title: '3-Qubit GHZ State',
    category: 'Entanglement',
    description: 'Greenberger–Horne–Zeilinger 3-qubit maximally entangled state (|000⟩ + |111⟩)/√2.',
    circuit: {
      schema_version: 1,
      num_qubits: 3,
      operations: [
        { gate_name: 'H', targets: [0], controls: [], theta: null, step: 0 },
        { gate_name: 'CNOT', targets: [1], controls: [0], theta: null, step: 1 },
        { gate_name: 'CNOT', targets: [2], controls: [1], theta: null, step: 2 },
      ],
    },
  },
  {
    id: 'superdense_coding',
    title: 'Superdense Coding',
    category: 'Protocols',
    description: 'Transmits two classical bits of information using only one transmitted qubit and an entangled pair.',
    circuit: {
      schema_version: 1,
      num_qubits: 2,
      operations: [
        { gate_name: 'H', targets: [0], controls: [], theta: null, step: 0 },
        { gate_name: 'CNOT', targets: [1], controls: [0], theta: null, step: 1 },
        { gate_name: 'X', targets: [0], controls: [], theta: null, step: 2 },
        { gate_name: 'Z', targets: [0], controls: [], theta: null, step: 3 },
        { gate_name: 'CNOT', targets: [1], controls: [0], theta: null, step: 4 },
        { gate_name: 'H', targets: [0], controls: [], theta: null, step: 5 },
      ],
    },
  },
  {
    id: 'grover_search',
    title: 'Grover Search (2-Qubit)',
    category: 'Algorithms',
    description: 'Quantum search algorithm finding marked state |11⟩ with 100% probability in 1 iteration.',
    circuit: {
      schema_version: 1,
      num_qubits: 2,
      operations: [
        // Equal superposition
        { gate_name: 'H', targets: [0], controls: [], theta: null, step: 0 },
        { gate_name: 'H', targets: [1], controls: [], theta: null, step: 1 },
        // Oracle for |11> (CZ gate)
        { gate_name: 'CZ', targets: [1], controls: [0], theta: null, step: 2 },
        // Diffusion operator
        { gate_name: 'H', targets: [0], controls: [], theta: null, step: 3 },
        { gate_name: 'H', targets: [1], controls: [], theta: null, step: 4 },
        { gate_name: 'X', targets: [0], controls: [], theta: null, step: 5 },
        { gate_name: 'X', targets: [1], controls: [], theta: null, step: 6 },
        { gate_name: 'CZ', targets: [1], controls: [0], theta: null, step: 7 },
        { gate_name: 'X', targets: [0], controls: [], theta: null, step: 8 },
        { gate_name: 'X', targets: [1], controls: [], theta: null, step: 9 },
        { gate_name: 'H', targets: [0], controls: [], theta: null, step: 10 },
        { gate_name: 'H', targets: [1], controls: [], theta: null, step: 11 },
      ],
    },
  },
  {
    id: 'quantum_teleportation',
    title: 'Quantum Teleportation',
    category: 'Protocols',
    description: 'Teleports an arbitrary quantum state from Qubit 0 to Qubit 2 using entanglement and Bell measurement.',
    circuit: {
      schema_version: 1,
      num_qubits: 3,
      operations: [
        // Prepare state on q0: RX(pi/3)
        { gate_name: 'RX', targets: [0], controls: [], theta: Math.PI / 3, step: 0 },
        // Create Bell pair between q1 and q2
        { gate_name: 'H', targets: [1], controls: [], theta: null, step: 1 },
        { gate_name: 'CNOT', targets: [2], controls: [1], theta: null, step: 2 },
        // Bell measurement between q0 and q1
        { gate_name: 'CNOT', targets: [1], controls: [0], theta: null, step: 3 },
        { gate_name: 'H', targets: [0], controls: [], theta: null, step: 4 },
      ],
    },
  },
  {
    id: 'qft_3qubit',
    title: '3-Qubit Quantum Fourier Transform',
    category: 'Fourier Transforms',
    description: 'Performs the Quantum Fourier Transform on a 3-qubit register.',
    circuit: {
      schema_version: 1,
      num_qubits: 3,
      operations: [
        { gate_name: 'H', targets: [0], controls: [], theta: null, step: 0 },
        { gate_name: 'RZ', targets: [0], controls: [], theta: Math.PI / 2, step: 1 },
        { gate_name: 'RZ', targets: [0], controls: [], theta: Math.PI / 4, step: 2 },
        { gate_name: 'H', targets: [1], controls: [], theta: null, step: 3 },
        { gate_name: 'RZ', targets: [1], controls: [], theta: Math.PI / 2, step: 4 },
        { gate_name: 'H', targets: [2], controls: [], theta: null, step: 5 },
        { gate_name: 'SWAP', targets: [0, 2], controls: [], theta: null, step: 6 },
      ],
    },
  },
  {
    id: 'deutsch_jozsa_balanced',
    title: 'Deutsch–Jozsa (Balanced)',
    category: 'Algorithms',
    description: 'Determines if a 2-bit function f(x) is balanced using 1 oracle call. Returns non-zero outcome (|11⟩).',
    circuit: {
      schema_version: 1,
      num_qubits: 3,
      operations: [
        { gate_name: 'X', targets: [2], controls: [], theta: null, step: 0 },
        { gate_name: 'H', targets: [0], controls: [], theta: null, step: 1 },
        { gate_name: 'H', targets: [1], controls: [], theta: null, step: 2 },
        { gate_name: 'H', targets: [2], controls: [], theta: null, step: 3 },
        { gate_name: 'CNOT', targets: [2], controls: [0], theta: null, step: 4 },
        { gate_name: 'CNOT', targets: [2], controls: [1], theta: null, step: 5 },
        { gate_name: 'H', targets: [0], controls: [], theta: null, step: 6 },
        { gate_name: 'H', targets: [1], controls: [], theta: null, step: 7 },
        { gate_name: 'MEASURE', targets: [0], controls: [], theta: null, step: 8 },
        { gate_name: 'MEASURE', targets: [1], controls: [], theta: null, step: 9 },
      ],
    },
  },
  {
    id: 'deutsch_jozsa_constant',
    title: 'Deutsch–Jozsa (Constant)',
    category: 'Algorithms',
    description: 'Determines if a 2-bit function f(x) is constant using 1 oracle call. Returns zero outcome (|00⟩).',
    circuit: {
      schema_version: 1,
      num_qubits: 3,
      operations: [
        { gate_name: 'X', targets: [2], controls: [], theta: null, step: 0 },
        { gate_name: 'H', targets: [0], controls: [], theta: null, step: 1 },
        { gate_name: 'H', targets: [1], controls: [], theta: null, step: 2 },
        { gate_name: 'H', targets: [2], controls: [], theta: null, step: 3 },
        { gate_name: 'X', targets: [2], controls: [], theta: null, step: 4 },
        { gate_name: 'H', targets: [0], controls: [], theta: null, step: 5 },
        { gate_name: 'H', targets: [1], controls: [], theta: null, step: 6 },
        { gate_name: 'MEASURE', targets: [0], controls: [], theta: null, step: 7 },
        { gate_name: 'MEASURE', targets: [1], controls: [], theta: null, step: 8 },
      ],
    },
  },
  {
    id: 'optimizer_demo',
    title: 'Redundant Circuit (Optimizer Demo)',
    category: 'Optimization Demo',
    description: 'Contains cancellable self-inverse gates (H-H, X-X) and combinable RZ rotations for testing CircuitOptimizer.',
    circuit: {
      schema_version: 1,
      num_qubits: 2,
      operations: [
        { gate_name: 'H', targets: [0], controls: [], theta: null, step: 0 },
        { gate_name: 'H', targets: [0], controls: [], theta: null, step: 1 },
        { gate_name: 'X', targets: [1], controls: [], theta: null, step: 2 },
        { gate_name: 'X', targets: [1], controls: [], theta: null, step: 3 },
        { gate_name: 'RZ', targets: [0], controls: [], theta: Math.PI / 4, step: 4 },
        { gate_name: 'RZ', targets: [0], controls: [], theta: Math.PI / 4, step: 5 },
        { gate_name: 'CNOT', targets: [1], controls: [0], theta: null, step: 6 },
      ],
    },
  },
];
