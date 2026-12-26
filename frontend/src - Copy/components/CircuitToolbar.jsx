import React from 'react';
import { 
  Play, 
  RotateCcw, 
  RotateCw, 
  Trash2, 
  Save, 
  FolderOpen, 
  Sparkles, 
  Zap, 
  Grid, 
  Plus, 
  Minus, 
  History,
  Sliders
} from 'lucide-react';

export const CircuitToolbar = ({
  numQubits,
  maxQubits = 4,
  onUpdateQubits,
  onRunSimulation,
  isSimulating,
  shots,
  setShots,
  seed,
  setSeed,
  includeHistory,
  setIncludeHistory,
  onUndo,
  onRedo,
  canUndo,
  canRedo,
  onClearCircuit,
  onOpenSaveModal,
  onOpenLoadModal,
  onOpenAnalyze,
  onOpenOptimize,
  onOpenMatrix,
  onAddStep,
  onRemoveStep,
  stepCount,
}) => {
  return (
    <div className="circuit-toolbar-container glass-card">
      <div className="toolbar-left-group">
        {/* Qubit Count Selector */}
        <div className="toolbar-item qubit-selector">
          <span className="toolbar-label">Qubits:</span>
          <div className="qubit-controls">
            <button
              className="btn-icon"
              onClick={() => onUpdateQubits(Math.max(1, numQubits - 1))}
              disabled={numQubits <= 1}
              title="Remove qubit"
            >
              <Minus size={14} />
            </button>
            <span className="qubit-number-display">{numQubits}</span>
            <button
              className="btn-icon"
              onClick={() => onUpdateQubits(Math.min(maxQubits, numQubits + 1))}
              disabled={numQubits >= maxQubits}
              title={`Add qubit (Max ${maxQubits})`}
            >
              <Plus size={14} />
            </button>
          </div>
        </div>

        {/* Step Manager */}
        <div className="toolbar-item step-manager">
          <span className="toolbar-label">Steps: {stepCount}</span>
          <div className="step-btn-group">
            <button className="btn-icon" onClick={onRemoveStep} disabled={stepCount <= 4} title="Remove rightmost step">
              <Minus size={14} />
            </button>
            <button className="btn-icon" onClick={onAddStep} title="Add step column">
              <Plus size={14} />
            </button>
          </div>
        </div>

        {/* Undo / Redo */}
        <div className="toolbar-divider" />
        <div className="toolbar-item undo-redo-group">
          <button className="btn-icon" onClick={onUndo} disabled={!canUndo} title="Undo (Ctrl+Z)">
            <RotateCcw size={15} />
          </button>
          <button className="btn-icon" onClick={onRedo} disabled={!canRedo} title="Redo (Ctrl+Y)">
            <RotateCw size={15} />
          </button>
          <button className="btn-icon btn-danger-hover" onClick={onClearCircuit} title="Clear entire circuit">
            <Trash2 size={15} />
          </button>
        </div>

        {/* Persistence */}
        <div className="toolbar-divider" />
        <div className="toolbar-item file-ops-group">
          <button className="btn-secondary btn-sm" onClick={onOpenSaveModal} title="Save circuit to JSON">
            <Save size={14} />
            <span>Save</span>
          </button>
          <button className="btn-secondary btn-sm" onClick={onOpenLoadModal} title="Load circuit from JSON">
            <FolderOpen size={14} />
            <span>Load</span>
          </button>
        </div>
      </div>

      <div className="toolbar-right-group">
        {/* Simulation Parameters */}
        <div className="toolbar-item sim-params">
          <label className="param-label" title="Number of measurement shots">
            <span>Shots:</span>
            <input
              type="number"
              className="shots-input"
              value={shots}
              onChange={(e) => setShots(e.target.value)}
              min="1"
              max="100000"
              step="100"
            />
          </label>

          {/* <label className="param-label" title="Optional random seed for reproducible sampling">
            <span>Seed:</span>
            <input
              type="text"
              className="seed-input"
              placeholder="Auto"
              value={seed}
              onChange={(e) => setSeed(e.target.value)}
            />
          </label> */}

          <label className="checkbox-label" title="Record statevector snapshot at each step">
            <input
              type="checkbox"
              checked={includeHistory}
              onChange={(e) => setIncludeHistory(e.target.checked)}
            />
            <span className="checkbox-text">History</span>
          </label>
        </div>

        <div className="toolbar-divider" />

        {/* Quick Tools */}
        <div className="toolbar-item tool-actions">
          <button className="btn-secondary btn-sm btn-purple-hover" onClick={onOpenAnalyze} title="AI Circuit Health Analysis">
            <Sparkles size={14} />
            <span>AI Health</span>
          </button>
          <button className="btn-secondary btn-sm btn-amber-hover" onClick={onOpenOptimize} title="Optimize Circuit (Identity & Cancellation)">
            <Zap size={14} />
            <span>Optimize</span>
          </button>
      
        </div>

        {/* Run Button */}
        <button 
          className="btn-primary btn-run-simulation" 
          onClick={onRunSimulation} 
          disabled={isSimulating}
          title="Simulate Quantum Circuit on Python Engine"
        >
          <Play size={16} className={isSimulating ? 'animate-spin' : ''} fill={isSimulating ? 'none' : 'currentColor'} />
          <span>{isSimulating ? 'Simulating...' : 'Run Simulation'}</span>
        </button>
      </div>

      <style>{`
        .circuit-toolbar-container {
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding: 10px 16px;
          border-radius: var(--radius-lg);
          gap: 16px;
          flex-wrap: wrap;
        }

        .toolbar-left-group, .toolbar-right-group {
          display: flex;
          align-items: center;
          gap: 12px;
          flex-wrap: wrap;
        }

        .toolbar-item {
          display: flex;
          align-items: center;
          gap: 8px;
        }

        .toolbar-label {
          font-size: 12.5px;
          font-weight: 600;
          color: var(--text-secondary);
        }

        .qubit-controls, .step-btn-group {
          display: flex;
          align-items: center;
          gap: 4px;
        }

        .qubit-number-display {
          font-family: var(--font-mono);
          font-size: 14px;
          font-weight: 700;
          color: var(--cyan-400);
          min-width: 20px;
          text-align: center;
        }

        .toolbar-divider {
          width: 1px;
          height: 24px;
          background: var(--border-subtle);
        }

        .btn-sm {
          padding: 6px 12px;
          font-size: 12.5px;
          gap: 6px;
        }

        .btn-danger-hover:hover {
          color: var(--rose-400);
          border-color: rgba(251, 113, 133, 0.4);
        }

        .btn-purple-hover:hover {
          color: var(--purple-400);
          border-color: rgba(168, 85, 247, 0.4);
        }

        .btn-amber-hover:hover {
          color: var(--amber-400);
          border-color: rgba(251, 191, 36, 0.4);
        }

        .param-label {
          display: flex;
          align-items: center;
          gap: 6px;
          font-size: 12px;
          color: var(--text-secondary);
          font-weight: 500;
        }

        .shots-input {
          width: 75px;
          padding: 5px 8px;
          font-family: var(--font-mono);
          font-size: 12px;
          font-weight: 600;
        }

        .seed-input {
          width: 60px;
          padding: 5px 8px;
          font-family: var(--font-mono);
          font-size: 12px;
        }

        .checkbox-label {
          display: flex;
          align-items: center;
          gap: 6px;
          font-size: 12px;
          color: var(--text-secondary);
          cursor: pointer;
          user-select: none;
        }

        .checkbox-label input[type="checkbox"] {
          accent-color: var(--cyan-400);
          cursor: pointer;
        }

        .btn-run-simulation {
          padding: 8px 18px;
          font-size: 13.5px;
          letter-spacing: 0.01em;
        }
      `}</style>
    </div>
  );
};
