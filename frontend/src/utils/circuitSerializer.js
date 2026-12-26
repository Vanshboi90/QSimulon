/**
 * circuitSerializer.js
 * Translates between the frontend interactive visual grid and the canonical
 * backend schema expected by simulator.save_load.circuit_from_dict.
 */

export const SUPPORTED_GATES = [
  // Single Qubit
  { name: 'H', label: 'H', fullName: 'Hadamard', category: 'Single Qubit', description: 'Creates equal superposition |0⟩ + |1⟩', qubits: 1 },
  { name: 'X', label: 'X', fullName: 'Pauli-X', category: 'Single Qubit', description: 'Bit-flip gate (NOT)', qubits: 1 },
  { name: 'Y', label: 'Y', fullName: 'Pauli-Y', category: 'Single Qubit', description: 'Bit & phase flip (rotation by π about Y)', qubits: 1 },
  { name: 'Z', label: 'Z', fullName: 'Pauli-Z', category: 'Single Qubit', description: 'Phase-flip gate (rotation by π about Z)', qubits: 1 },
  { name: 'S', label: 'S', fullName: 'Phase (S)', category: 'Single Qubit', description: 'Phase gate (rotation by π/2 about Z)', qubits: 1 },
  { name: 'SDG', label: 'S†', fullName: 'S-Dagger', category: 'Single Qubit', description: 'Inverse phase gate (-π/2 about Z)', qubits: 1 },
  { name: 'T', label: 'T', fullName: 'T Gate', category: 'Single Qubit', description: 'π/4 phase gate (π/8 gate)', qubits: 1 },
  { name: 'TDG', label: 'T†', fullName: 'T-Dagger', category: 'Single Qubit', description: 'Inverse T gate (-π/4 about Z)', qubits: 1 },
  { name: 'I', label: 'I', fullName: 'Identity', category: 'Single Qubit', description: 'Leaves qubit state unchanged', qubits: 1 },
  { name: 'MEASURE', label: 'M', fullName: 'Measurement', category: 'Measurement', description: 'Measures qubit state in computational basis (|0⟩ or |1⟩)', qubits: 1 },

  // Controlled / Multi Qubit
  { name: 'CNOT', label: 'CX', fullName: 'Controlled-NOT', category: 'Two Qubit', description: 'Flips target qubit when control is |1⟩', qubits: 2, isControlled: true },
  { name: 'CZ', label: 'CZ', fullName: 'Controlled-Z', category: 'Two Qubit', description: 'Applies Z gate to target when control is |1⟩', qubits: 2, isControlled: true },
  { name: 'SWAP', label: 'SWAP', fullName: 'Swap Gate', category: 'Two Qubit', description: 'Exchanges states of two qubits', qubits: 2 },
  { name: 'CCX', label: 'CCX', fullName: 'Toffoli (CCNOT)', category: 'Three Qubit', description: 'Flips target if both controls are |1⟩', qubits: 3, isControlled: true },
  { name: 'CSWAP', label: 'CSWAP', fullName: 'Fredkin (CSWAP)', category: 'Three Qubit', description: 'Swaps two targets if control is |1⟩', qubits: 3, isControlled: true },

  // Parameterized
  { name: 'RX', label: 'RX(θ)', fullName: 'X-Rotation', category: 'Parameterized', description: 'Rotation by angle θ around X-axis', qubits: 1, isParameterized: true, defaultTheta: Math.PI / 2 },
  { name: 'RY', label: 'RY(θ)', fullName: 'Y-Rotation', category: 'Parameterized', description: 'Rotation by angle θ around Y-axis', qubits: 1, isParameterized: true, defaultTheta: Math.PI / 2 },
  { name: 'RZ', label: 'RZ(θ)', fullName: 'Z-Rotation', category: 'Parameterized', description: 'Rotation by angle θ around Z-axis', qubits: 1, isParameterized: true, defaultTheta: Math.PI / 2 },
  { name: 'PHASE', label: 'P(θ)', fullName: 'Phase Shift', category: 'Parameterized', description: 'Arbitrary phase shift θ on |1⟩', qubits: 1, isParameterized: true, defaultTheta: Math.PI / 2 },
];

/**
 * Parses user angle string into radians float number.
 * Supports: 'pi', 'pi/2', '3*pi/4', '-pi/4', '2*pi', '0.5', '1.57', etc.
 */
export function parseAngleExpression(str) {
  if (typeof str === 'number') return isNaN(str) ? 0 : str;
  if (!str || typeof str !== 'string') return 0;

  const clean = str.trim().toLowerCase().replace(/\s+/g, '');
  if (clean === '0') return 0;

  try {
    let expr = clean
      .replace(/π/g, 'pi')
      .replace(/pi/g, String(Math.PI));

    // Evaluate basic arithmetic safely
    if (/^[0-9.+\-*/()]+$/.test(expr)) {
      // Safe math evaluator without eval()
      const fn = new Function(`return (${expr})`);
      const val = fn();
      return typeof val === 'number' && !isNaN(val) ? val : 0;
    }
  } catch (e) {
    console.warn('Failed to parse angle expression:', str, e);
  }

  const num = parseFloat(str);
  return isNaN(num) ? 0 : num;
}

/**
 * Formats a radian angle to human-readable string like 'π/2', 'π/4', '3π/2', etc.
 */
export function formatAngle(theta) {
  if (theta === null || theta === undefined) return '';
  const pi = Math.PI;
  const tol = 1e-4;

  if (Math.abs(theta) < tol) return '0';
  if (Math.abs(theta - pi) < tol) return 'π';
  if (Math.abs(theta + pi) < tol) return '-π';
  if (Math.abs(theta - pi / 2) < tol) return 'π/2';
  if (Math.abs(theta + pi / 2) < tol) return '-π/2';
  if (Math.abs(theta - pi / 4) < tol) return 'π/4';
  if (Math.abs(theta + pi / 4) < tol) return '-π/4';
  if (Math.abs(theta - 3 * pi / 4) < tol) return '3π/4';
  if (Math.abs(theta - 3 * pi / 2) < tol) return '3π/2';
  if (Math.abs(theta - 2 * pi) < tol) return '2π';

  return (theta / pi).toFixed(2).replace(/\.00$/, '') + 'π';
}

/**
 * Converts internal grid representation into canonical backend Circuit schema.
 * @param {number} numQubits - Number of qubits
 * @param {Array<Array<Object|null>>} grid - 2D array [colIndex][qubitIndex]
 */
export function gridToCircuit(numQubits, grid) {
  const operations = [];
  let stepIndex = 0;

  for (let col = 0; col < grid.length; col++) {
    const colGates = grid[col];
    if (!colGates) continue;

    const visitedQubits = new Set();

    for (let q = 0; q < numQubits; q++) {
      if (visitedQubits.has(q)) continue;
      const cell = colGates[q];
      if (!cell) continue;

      const gateName = (cell.gate_name || cell.name || '').toUpperCase();
      const meta = SUPPORTED_GATES.find((g) => g.name === gateName) || { name: gateName, qubits: 1 };

      let targets = [];
      let controls = [];
      let theta = null;

      if (cell.theta !== undefined && cell.theta !== null) {
        theta = parseAngleExpression(cell.theta);
      }

      if (gateName === 'CNOT' || gateName === 'CX' || gateName === 'CZ') {
        const controlQ = cell.control !== undefined ? cell.control : (cell.controls ? cell.controls[0] : q);
        const targetQ = cell.target !== undefined ? cell.target : (cell.targets ? cell.targets[0] : (q + 1) % numQubits);
        controls = [controlQ];
        targets = [targetQ];
        visitedQubits.add(controlQ);
        visitedQubits.add(targetQ);
      } else if (gateName === 'SWAP') {
        const targetsArray = cell.targets || [q, cell.target2 !== undefined ? cell.target2 : (q + 1) % numQubits];
        targets = targetsArray.slice(0, 2);
        targets.forEach((t) => visitedQubits.add(t));
      } else if (gateName === 'CCX' || gateName === 'TOFFOLI') {
        const c1 = cell.controls ? cell.controls[0] : 0;
        const c2 = cell.controls ? cell.controls[1] : 1;
        const t = cell.targets ? cell.targets[0] : 2;
        controls = [c1, c2];
        targets = [t];
        controls.forEach((c) => visitedQubits.add(c));
        visitedQubits.add(t);
      } else if (gateName === 'CSWAP' || gateName === 'FREDKIN') {
        const c = cell.controls ? cell.controls[0] : 0;
        const t1 = cell.targets ? cell.targets[0] : 1;
        const t2 = cell.targets ? cell.targets[1] : 2;
        controls = [c];
        targets = [t1, t2];
        visitedQubits.add(c);
        targets.forEach((t) => visitedQubits.add(t));
      } else {
        // Single qubit gate or parameterized single qubit gate
        targets = [q];
        visitedQubits.add(q);
      }

      operations.push({
        gate_name: gateName,
        targets,
        controls,
        theta,
        step: stepIndex,
      });
      stepIndex++;
    }
  }

  return {
    schema_version: 1,
    num_qubits: numQubits,
    operations,
  };
}

/**
 * Converts a backend canonical Circuit schema into a 2D interactive UI grid.
 * @param {Object} circuit - { num_qubits, operations }
 * @param {number} minSteps - minimum number of steps to pad the grid with
 */
export function circuitToGrid(circuit, minSteps = 10) {
  const numQubits = circuit.num_qubits || 2;
  const operations = circuit.operations || [];

  // Create grid structure
  const stepCount = Math.max(operations.length, minSteps);
  const grid = Array.from({ length: stepCount }, () => Array(numQubits).fill(null));

  operations.forEach((op, step) => {
    const gateName = op.gate_name.toUpperCase();
    const col = step < grid.length ? step : grid.length - 1;

    if (gateName === 'CNOT' || gateName === 'CX' || gateName === 'CZ') {
      const ctrl = op.controls && op.controls.length > 0 ? op.controls[0] : 0;
      const tgt = op.targets && op.targets.length > 0 ? op.targets[0] : 1;

      // Place control node
      if (ctrl < numQubits) {
        grid[col][ctrl] = {
          gate_name: gateName,
          type: 'control_point',
          target: tgt,
          control: ctrl,
          controls: [ctrl],
          targets: [tgt],
        };
      }
      // Place target gate
      if (tgt < numQubits) {
        grid[col][tgt] = {
          gate_name: gateName,
          type: 'target_gate',
          target: tgt,
          control: ctrl,
          controls: [ctrl],
          targets: [tgt],
        };
      }
    } else if (gateName === 'SWAP') {
      const t1 = op.targets && op.targets.length > 0 ? op.targets[0] : 0;
      const t2 = op.targets && op.targets.length > 1 ? op.targets[1] : 1;
      if (t1 < numQubits) {
        grid[col][t1] = { gate_name: 'SWAP', type: 'swap_node', targets: [t1, t2] };
      }
      if (t2 < numQubits) {
        grid[col][t2] = { gate_name: 'SWAP', type: 'swap_node', targets: [t1, t2] };
      }
    } else if (gateName === 'CCX' || gateName === 'TOFFOLI') {
      const c1 = op.controls ? op.controls[0] : 0;
      const c2 = op.controls ? op.controls[1] : 1;
      const tgt = op.targets ? op.targets[0] : 2;
      if (c1 < numQubits) grid[col][c1] = { gate_name: 'CCX', type: 'control_point', controls: [c1, c2], targets: [tgt] };
      if (c2 < numQubits) grid[col][c2] = { gate_name: 'CCX', type: 'control_point', controls: [c1, c2], targets: [tgt] };
      if (tgt < numQubits) grid[col][tgt] = { gate_name: 'CCX', type: 'target_gate', controls: [c1, c2], targets: [tgt] };
    } else if (gateName === 'CSWAP' || gateName === 'FREDKIN') {
      const c = op.controls ? op.controls[0] : 0;
      const t1 = op.targets ? op.targets[0] : 1;
      const t2 = op.targets ? op.targets[1] : 2;
      if (c < numQubits) grid[col][c] = { gate_name: 'CSWAP', type: 'control_point', controls: [c], targets: [t1, t2] };
      if (t1 < numQubits) grid[col][t1] = { gate_name: 'CSWAP', type: 'swap_node', controls: [c], targets: [t1, t2] };
      if (t2 < numQubits) grid[col][t2] = { gate_name: 'CSWAP', type: 'swap_node', controls: [c], targets: [t1, t2] };
    } else {
      // Single qubit gate
      const target = op.targets && op.targets.length > 0 ? op.targets[0] : 0;
      if (target < numQubits) {
        grid[col][target] = {
          gate_name: gateName,
          theta: op.theta,
          targets: [target],
          controls: [],
        };
      }
    }
  });

  return { numQubits, grid };
}
