import React, { useState } from 'react';
import { Gate } from './Gate';
import { ControlGate } from './ControlGate';
import { ParameterModal } from './ParameterModal';
import { Plus, Trash2, ArrowRight } from 'lucide-react';

export const CircuitGrid = ({
  numQubits,
  grid,
  onGridChange,
  selectedGate,
  onClearSelectedGate,
  onAddStep,
  onRemoveStep,
}) => {
  const [editingParamGate, setEditingParamGate] = useState(null);
  const [hoveredCell, setHoveredCell] = useState(null);

  const stepCount = grid.length;

  const handleCellClick = (stepIndex, qubitIndex) => {
    if (!selectedGate) {
      // If cell already has gate, check if it's parameterized
      const currentCell = grid[stepIndex]?.[qubitIndex];
      if (currentCell && currentCell.theta !== undefined && currentCell.theta !== null) {
        setEditingParamGate({ ...currentCell, stepIndex, qubitIndex });
      }
      return;
    }

    const gateName = selectedGate.name;
    const newGrid = grid.map((col) => [...col]);

    if (gateName === 'CNOT' || gateName === 'CX' || gateName === 'CZ') {
      // Two-qubit gate: default control on clicked qubit, target on next qubit
      const controlQ = qubitIndex;
      const targetQ = (qubitIndex + 1) % numQubits;

      newGrid[stepIndex][controlQ] = {
        gate_name: gateName,
        type: 'control_point',
        control: controlQ,
        target: targetQ,
        controls: [controlQ],
        targets: [targetQ],
      };
      newGrid[stepIndex][targetQ] = {
        gate_name: gateName,
        type: 'target_gate',
        control: controlQ,
        target: targetQ,
        controls: [controlQ],
        targets: [targetQ],
      };
    } else if (gateName === 'SWAP') {
      const t1 = qubitIndex;
      const t2 = (qubitIndex + 1) % numQubits;
      newGrid[stepIndex][t1] = { gate_name: 'SWAP', type: 'swap_node', targets: [t1, t2] };
      newGrid[stepIndex][t2] = { gate_name: 'SWAP', type: 'swap_node', targets: [t1, t2] };
    } else if (gateName === 'CCX') {
      if (numQubits >= 3) {
        const c1 = 0;
        const c2 = 1;
        const tgt = 2;
        newGrid[stepIndex][c1] = { gate_name: 'CCX', type: 'control_point', controls: [c1, c2], targets: [tgt] };
        newGrid[stepIndex][c2] = { gate_name: 'CCX', type: 'control_point', controls: [c1, c2], targets: [tgt] };
        newGrid[stepIndex][tgt] = { gate_name: 'CCX', type: 'target_gate', controls: [c1, c2], targets: [tgt] };
      } else {
        newGrid[stepIndex][qubitIndex] = { gate_name: 'X', targets: [qubitIndex], controls: [] };
      }
    } else if (selectedGate.isParameterized) {
      newGrid[stepIndex][qubitIndex] = {
        gate_name: gateName,
        theta: selectedGate.defaultTheta ?? Math.PI / 2,
        targets: [qubitIndex],
        controls: [],
      };
      // Automatically open modal to adjust angle if desired
      setEditingParamGate({
        gate_name: gateName,
        theta: selectedGate.defaultTheta ?? Math.PI / 2,
        stepIndex,
        qubitIndex,
      });
    } else {
      // Regular single qubit gate
      newGrid[stepIndex][qubitIndex] = {
        gate_name: gateName,
        targets: [qubitIndex],
        controls: [],
      };
    }

    onGridChange(newGrid);
  };

  const handleDropOnCell = (e, stepIndex, qubitIndex) => {
    e.preventDefault();
    try {
      const data = JSON.parse(e.dataTransfer.getData('text/plain'));
      if (data && data.name) {
        const fakeSelected = data;
        const gateName = fakeSelected.name;
        const newGrid = grid.map((col) => [...col]);

        if (gateName === 'CNOT' || gateName === 'CX' || gateName === 'CZ') {
          const controlQ = qubitIndex;
          const targetQ = (qubitIndex + 1) % numQubits;
          newGrid[stepIndex][controlQ] = { gate_name: gateName, type: 'control_point', control: controlQ, target: targetQ, controls: [controlQ], targets: [targetQ] };
          newGrid[stepIndex][targetQ] = { gate_name: gateName, type: 'target_gate', control: controlQ, target: targetQ, controls: [controlQ], targets: [targetQ] };
        } else if (gateName === 'SWAP') {
          const t1 = qubitIndex;
          const t2 = (qubitIndex + 1) % numQubits;
          newGrid[stepIndex][t1] = { gate_name: 'SWAP', type: 'swap_node', targets: [t1, t2] };
          newGrid[stepIndex][t2] = { gate_name: 'SWAP', type: 'swap_node', targets: [t1, t2] };
        } else if (fakeSelected.isParameterized) {
          newGrid[stepIndex][qubitIndex] = {
            gate_name: gateName,
            theta: fakeSelected.defaultTheta ?? Math.PI / 2,
            targets: [qubitIndex],
            controls: [],
          };
          setEditingParamGate({
            gate_name: gateName,
            theta: fakeSelected.defaultTheta ?? Math.PI / 2,
            stepIndex,
            qubitIndex,
          });
        } else {
          newGrid[stepIndex][qubitIndex] = { gate_name: gateName, targets: [qubitIndex], controls: [] };
        }

        onGridChange(newGrid);
      }
    } catch (err) {
      console.warn('Drop error:', err);
    }
  };

  const handleRemoveGate = (stepIndex, qubitIndex) => {
    const newGrid = grid.map((col) => [...col]);
    const cell = newGrid[stepIndex][qubitIndex];
    if (!cell) return;

    // If multi-qubit gate, clear associated control/target nodes in the same step
    if (cell.type === 'control_point' || cell.type === 'target_gate' || cell.type === 'swap_node') {
      for (let q = 0; q < numQubits; q++) {
        const other = newGrid[stepIndex][q];
        if (other && other.gate_name === cell.gate_name) {
          newGrid[stepIndex][q] = null;
        }
      }
    } else {
      newGrid[stepIndex][qubitIndex] = null;
    }

    onGridChange(newGrid);
  };

  const handleSaveParamAngle = (newTheta) => {
    if (!editingParamGate) return;
    const { stepIndex, qubitIndex } = editingParamGate;
    const newGrid = grid.map((col) => [...col]);
    if (newGrid[stepIndex]?.[qubitIndex]) {
      newGrid[stepIndex][qubitIndex] = {
        ...newGrid[stepIndex][qubitIndex],
        theta: newTheta,
      };
      onGridChange(newGrid);
    }
    setEditingParamGate(null);
  };

  // Helper to find vertical lines in each step column
  const getControlLinesForColumn = (stepIndex) => {
    const col = grid[stepIndex];
    if (!col) return [];

    const lines = [];
    const multiQubitGates = new Map();

    for (let q = 0; q < numQubits; q++) {
      const cell = col[q];
      if (cell && (cell.type === 'control_point' || cell.type === 'target_gate' || cell.type === 'swap_node')) {
        const key = cell.gate_name;
        if (!multiQubitGates.has(key)) {
          multiQubitGates.set(key, []);
        }
        multiQubitGates.get(key).push(q);
      }
    }

    multiQubitGates.forEach((qubits) => {
      if (qubits.length >= 2) {
        const minQ = Math.min(...qubits);
        const maxQ = Math.max(...qubits);
        lines.push({ minQ, maxQ });
      }
    });

    return lines;
  };

  return (
    <div className="circuit-grid-container glass-card">
      <div className="circuit-grid-header">
        <div className="grid-instructions">
          {selectedGate ? (
            <span className="selected-gate-active">
              Placing: <strong>{selectedGate.label} ({selectedGate.fullName})</strong> — Click on any wire to place
            </span>
          ) : (
            <span className="idle-instruction">
              Select a gate from the palette on the left, or drag onto the circuit wires below.
            </span>
          )}
        </div>
        {selectedGate && (
          <button className="btn-secondary btn-sm" onClick={onClearSelectedGate}>
            Cancel Selection
          </button>
        )}
      </div>

      <div className="circuit-scroll-area">
        <div className="circuit-matrix">
          {/* Wire Labels Column */}
          <div className="wire-labels-column">
            <div className="step-header-cell label-header">Qubit</div>
            {Array.from({ length: numQubits }).map((_, qIndex) => (
              <div key={qIndex} className="wire-label-row">
                <span className="qubit-badge">q{qIndex}</span>
                <span className="ket-zero">|0⟩</span>
              </div>
            ))}
          </div>

          {/* Step Columns */}
          <div className="steps-container">
            {grid.map((col, stepIndex) => {
              const controlLines = getControlLinesForColumn(stepIndex);

              return (
                <div key={stepIndex} className="step-column">
                  {/* Step Header */}
                  <div className="step-header-cell">
                    Step {stepIndex}
                  </div>

                  {/* Step Cells & Wire Lines */}
                  <div className="step-cells-wrapper">
                    {/* Control Connection Line SVG */}
                    {controlLines.map((line, lIdx) => {
                      const top = line.minQ * 64 + 32;
                      const height = (line.maxQ - line.minQ) * 64;
                      return (
                        <div
                          key={lIdx}
                          className="control-vertical-line"
                          style={{
                            top: `${top}px`,
                            height: `${height}px`,
                          }}
                        />
                      );
                    })}

                    {Array.from({ length: numQubits }).map((_, qubitIndex) => {
                      const cell = col[qubitIndex];
                      const isHovered = hoveredCell?.step === stepIndex && hoveredCell?.qubit === qubitIndex;

                      return (
                        <div
                          key={qubitIndex}
                          className={`circuit-cell ${isHovered && selectedGate ? 'cell-hovered' : ''}`}
                          onClick={() => handleCellClick(stepIndex, qubitIndex)}
                          onMouseEnter={() => setHoveredCell({ step: stepIndex, qubit: qubitIndex })}
                          onMouseLeave={() => setHoveredCell(null)}
                          onDragOver={(e) => e.preventDefault()}
                          onDrop={(e) => handleDropOnCell(e, stepIndex, qubitIndex)}
                        >
                          {/* Horizontal Quantum Wire Line */}
                          <div className="horizontal-wire" />

                          {/* Cell Content */}
                          {cell ? (
                            cell.type === 'control_point' || cell.type === 'target_gate' || cell.type === 'swap_node' ? (
                              <ControlGate
                                cell={cell}
                                onRemove={() => handleRemoveGate(stepIndex, qubitIndex)}
                              />
                            ) : (
                              <Gate
                                cell={cell}
                                onRemove={() => handleRemoveGate(stepIndex, qubitIndex)}
                                onConfigureParameter={(data) => setEditingParamGate({ ...data, stepIndex, qubitIndex })}
                              />
                            )
                          ) : (
                            <div className="empty-cell-placeholder" />
                          )}
                        </div>
                      );
                    })}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* Parameter Dialog */}
      <ParameterModal
        isOpen={Boolean(editingParamGate)}
        gateData={editingParamGate}
        onApply={handleSaveParamAngle}
        onCancel={() => setEditingParamGate(null)}
      />

      <style>{`
        .circuit-grid-container {
          display: flex;
          flex-direction: column;
          padding: 16px;
          border-radius: var(--radius-lg);
          overflow: hidden;
          background: rgba(10, 15, 33, 0.7);
        }

        .circuit-grid-header {
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding-bottom: 12px;
          margin-bottom: 12px;
          border-bottom: 1px solid var(--border-subtle);
          font-size: 13px;
        }

        .selected-gate-active {
          color: var(--cyan-400);
          font-weight: 500;
        }

        .idle-instruction {
          color: var(--text-muted);
        }

        .circuit-scroll-area {
          overflow-x: auto;
          overflow-y: hidden;
          padding-bottom: 12px;
        }

        .circuit-matrix {
          display: flex;
          align-items: flex-start;
          min-width: max-content;
        }

        .wire-labels-column {
          display: flex;
          flex-direction: column;
          position: sticky;
          left: 0;
          background: #090d20;
          z-index: 20;
          border-right: 1px solid var(--border-subtle);
          box-shadow: 4px 0 12px rgba(0, 0, 0, 0.3);
        }

        .label-header {
          font-weight: 700;
          color: var(--text-muted);
        }

        .wire-label-row {
          height: 64px;
          display: flex;
          align-items: center;
          gap: 8px;
          padding: 0 16px;
        }

        .qubit-badge {
          font-family: var(--font-mono);
          font-weight: 700;
          font-size: 13px;
          color: var(--cyan-400);
          background: rgba(0, 242, 254, 0.1);
          padding: 3px 8px;
          border-radius: var(--radius-sm);
          border: 1px solid rgba(0, 242, 254, 0.25);
        }

        .ket-zero {
          font-family: var(--font-mono);
          font-size: 13px;
          color: var(--text-muted);
        }

        .steps-container {
          display: flex;
          align-items: flex-start;
        }

        .step-column {
          display: flex;
          flex-direction: column;
          width: 72px;
          min-width: 72px;
          border-right: 1px dashed rgba(148, 163, 184, 0.08);
        }

        .step-header-cell {
          height: 32px;
          display: flex;
          align-items: center;
          justify-content: center;
          font-family: var(--font-mono);
          font-size: 11px;
          font-weight: 600;
          color: var(--text-muted);
          border-bottom: 1px solid var(--border-subtle);
        }

        .step-cells-wrapper {
          display: flex;
          flex-direction: column;
          position: relative;
        }

        .circuit-cell {
          height: 64px;
          display: flex;
          align-items: center;
          justify-content: center;
          position: relative;
          cursor: pointer;
        }

        .horizontal-wire {
          position: absolute;
          left: 0;
          right: 0;
          top: 50%;
          height: 2px;
          background: linear-gradient(90deg, rgba(0, 242, 254, 0.35), rgba(147, 51, 234, 0.35));
          transform: translateY(-50%);
          z-index: 1;
          pointer-events: none;
        }

        .empty-cell-placeholder {
          width: 32px;
          height: 32px;
          border-radius: var(--radius-sm);
          border: 1px dashed transparent;
          transition: all var(--transition-fast);
          z-index: 2;
        }

        .cell-hovered .empty-cell-placeholder {
          border-color: var(--cyan-400);
          background: rgba(0, 242, 254, 0.1);
        }

        .control-vertical-line {
          position: absolute;
          left: 50%;
          width: 2px;
          background: var(--cyan-400);
          box-shadow: 0 0 10px rgba(0, 242, 254, 0.6);
          transform: translateX(-50%);
          z-index: 3;
          pointer-events: none;
        }
      `}</style>
    </div>
  );
};
