import React, { useState, useEffect } from 'react';
import { Gate } from './Gate';
import { ControlGate } from './ControlGate';
import { ParameterModal } from './ParameterModal';
import { ChevronsUp, ChevronsDown, Cpu } from 'lucide-react';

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
  const [pendingControlCell, setPendingControlCell] = useState(null);

  // Persistence for collapsed state
  const [isCollapsed, setIsCollapsed] = useState(() => {
    if (typeof window === 'undefined') return false;
    try {
      const stored = localStorage.getItem('qsimulon.circuitGrid.collapsed');
      return stored ? JSON.parse(stored) : false;
    } catch (e) {
      return false;
    }
  });

  useEffect(() => {
    if (typeof window !== 'undefined') {
      try {
        localStorage.setItem('qsimulon.circuitGrid.collapsed', JSON.stringify(isCollapsed));
      } catch (e) {
        console.warn('Failed to save qsimulon.circuitGrid.collapsed:', e);
      }
    }
  }, [isCollapsed]);

  const toggleCollapse = () => {
    setIsCollapsed((prev) => !prev);
  };

  React.useEffect(() => {
    setPendingControlCell(null);
  }, [selectedGate]);

  const stepCount = grid.length;

  const canPlaceMultiQubitGate = (stepIndex, startQ, endQ) => {
    const minQ = Math.min(startQ, endQ);
    const maxQ = Math.max(startQ, endQ);

    for (let q = minQ; q <= maxQ; q++) {
      if (q === startQ || q === endQ) continue;
      const cell = grid[stepIndex]?.[q];
      if (cell !== null && cell !== undefined) {
        return false;
      }
    }
    return true;
  };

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
    const isTwoQubit = selectedGate.isControlled || gateName === 'SWAP' || selectedGate.qubits === 2;

    if (isTwoQubit) {
      if (!pendingControlCell || pendingControlCell.stepIndex !== stepIndex) {
        setPendingControlCell({ stepIndex, qubitIndex, gateName });
        return;
      }

      const controlQ = pendingControlCell.qubitIndex;
      const targetQ = qubitIndex;

      if (controlQ === targetQ) {
        setPendingControlCell(null);
        return;
      }

      if (!canPlaceMultiQubitGate(stepIndex, controlQ, targetQ)) {
        console.warn(`Cannot place ${gateName}: Intermediate qubit wire is occupied in step ${stepIndex}.`);
        return;
      }

      const newGrid = grid.map((col) => [...col]);
      if (gateName === 'SWAP') {
        newGrid[stepIndex][controlQ] = { gate_name: 'SWAP', type: 'swap_node', targets: [controlQ, targetQ] };
        newGrid[stepIndex][targetQ] = { gate_name: 'SWAP', type: 'swap_node', targets: [controlQ, targetQ] };
      } else {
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
      }

      setPendingControlCell(null);
      onGridChange(newGrid);
      return;
    }

    const newGrid = grid.map((col) => [...col]);

    if (gateName === 'CCX') {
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

        if (gateName === 'CNOT' || gateName === 'CX' || gateName === 'CZ' || gateName === 'SWAP') {
          const controlQ = qubitIndex;
          let targetQ = null;
          const candidates = [];
          for (let offset = 1; offset < numQubits; offset++) {
            candidates.push((controlQ + offset) % numQubits);
          }
          for (const cand of candidates) {
            if (canPlaceMultiQubitGate(stepIndex, controlQ, cand)) {
              targetQ = cand;
              break;
            }
          }
          if (targetQ === null) {
            console.warn('No collision-free target qubit available in this step column.');
            return;
          }

          if (gateName === 'SWAP') {
            newGrid[stepIndex][controlQ] = { gate_name: 'SWAP', type: 'swap_node', targets: [controlQ, targetQ] };
            newGrid[stepIndex][targetQ] = { gate_name: 'SWAP', type: 'swap_node', targets: [controlQ, targetQ] };
          } else {
            newGrid[stepIndex][controlQ] = { gate_name: gateName, type: 'control_point', control: controlQ, target: targetQ, controls: [controlQ], targets: [targetQ] };
            newGrid[stepIndex][targetQ] = { gate_name: gateName, type: 'target_gate', control: controlQ, target: targetQ, controls: [controlQ], targets: [targetQ] };
          }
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

    if (cell.type === 'control_point' || cell.type === 'target_gate' || cell.type === 'swap_node') {
      for (let q = 0; q < numQubits; q++) {
        const other = newGrid[stepIndex][q];
        if (other && (other.gate_name === cell.gate_name)) {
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

  const getControlLinesForColumn = (stepIndex) => {
    const col = grid[stepIndex];
    if (!col) return [];

    const lines = [];
    const multiQubitGates = new Map();

    for (let q = 0; q < numQubits; q++) {
      const cell = col[q];
      if (cell && (cell.type === 'control_point' || cell.type === 'target_gate' || cell.type === 'swap_node')) {
        let key = cell.gate_name;
        if (cell.controls && cell.targets) {
          key = `${cell.gate_name}_c${cell.controls.slice().sort().join('_')}_t${cell.targets.slice().sort().join('_')}`;
        } else if (cell.targets) {
          key = `${cell.gate_name}_t${cell.targets.slice().sort().join('_')}`;
        } else if (cell.control !== undefined && cell.target !== undefined) {
          key = `${cell.gate_name}_c${cell.control}_t${cell.target}`;
        }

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
    <div className={`circuit-grid-container glass-card ${isCollapsed ? 'collapsed' : ''}`}>
      <div className="circuit-grid-header">
        <div className="grid-header-left">
          <Cpu size={16} className="text-cyan-400" />
          <h3 className="circuit-grid-title">Circuit Wires & Grid</h3>
          {isCollapsed && (
            <div className="collapsed-qubit-badges">
              {Array.from({ length: numQubits }).map((_, qIndex) => (
                <span key={qIndex} className="qubit-badge badge-sm">q{qIndex}</span>
              ))}
              <span className="collapsed-step-count">({stepCount} Steps)</span>
            </div>
          )}
        </div>

        <div className="grid-header-actions">
          {!isCollapsed && selectedGate && (
            <button className="btn-secondary btn-sm" onClick={onClearSelectedGate}>
              Cancel Selection
            </button>
          )}

          <button
            className="collapse-toggle-btn"
            onClick={toggleCollapse}
            aria-label={isCollapsed ? 'Expand circuit grid' : 'Collapse circuit grid'}
            title={isCollapsed ? 'Expand circuit grid' : 'Collapse circuit grid'}
          >
            {isCollapsed ? <ChevronsDown size={16} /> : <ChevronsUp size={16} />}
          </button>
        </div>
      </div>

      {!isCollapsed ? (
        <>
          <div className="grid-instructions-bar">
            {selectedGate ? (
              pendingControlCell ? (
                <span className="selected-gate-active">
                  Control set at <strong>q{pendingControlCell.qubitIndex}</strong> (Step {pendingControlCell.stepIndex}) — Click target qubit wire in Step {pendingControlCell.stepIndex}
                </span>
              ) : (
                <span className="selected-gate-active">
                  Placing: <strong>{selectedGate.label} ({selectedGate.fullName})</strong> — {selectedGate.isControlled || selectedGate.name === 'SWAP' ? 'Click control wire, then click target wire' : 'Click on any wire to place'}
                </span>
              )
            ) : (
              <span className="idle-instruction">
                Select a gate from the palette on the left, or drag onto the circuit wires below.
              </span>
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

                              {pendingControlCell?.stepIndex === stepIndex && pendingControlCell?.qubitIndex === qubitIndex && !cell && (
                                <div className="pending-control-dot" title="Control qubit set. Click target qubit wire." />
                              )}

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
        </>
      ) : null}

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
          background: var(--bg-card);
          transition: all 0.2s ease-in-out;
        }

        .circuit-grid-container.collapsed {
          padding: 12px 16px;
        }

        .circuit-grid-header {
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding-bottom: 8px;
          margin-bottom: 8px;
          border-bottom: 1px solid var(--border-subtle);
          font-size: 13px;
        }

        .circuit-grid-container.collapsed .circuit-grid-header {
          padding-bottom: 0;
          margin-bottom: 0;
          border-bottom: none;
        }

        .grid-header-left {
          display: flex;
          align-items: center;
          gap: 10px;
        }

        .circuit-grid-title {
          font-size: 15px;
          font-weight: 700;
          letter-spacing: -0.01em;
        }

        .collapsed-qubit-badges {
          display: flex;
          align-items: center;
          gap: 6px;
          margin-left: 8px;
        }

        .badge-sm {
          font-size: 11px;
          padding: 1px 6px;
        }

        .collapsed-step-count {
          font-size: 12px;
          color: var(--text-muted);
          margin-left: 4px;
        }

        .grid-header-actions {
          display: flex;
          align-items: center;
          gap: 8px;
        }

        .grid-instructions-bar {
          margin-bottom: 12px;
          font-size: 12.5px;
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
          background: var(--bg-secondary);
          z-index: 20;
          border-right: 1px solid var(--border-subtle);
          box-shadow: 4px 0 12px rgba(15, 23, 42, 0.05);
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
          color: var(--cyan-500);
          background: rgba(2, 132, 199, 0.08);
          padding: 3px 8px;
          border-radius: var(--radius-sm);
          border: 1px solid var(--border-accent);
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

        .pending-control-dot {
          width: 18px;
          height: 18px;
          border-radius: 50%;
          background: var(--cyan-400);
          box-shadow: 0 0 16px rgba(0, 242, 254, 0.9);
          position: absolute;
          z-index: 6;
          pointer-events: none;
        }
      `}</style>
    </div>
  );
};
