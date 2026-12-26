import React, { useState, useEffect, useCallback, useRef } from 'react';
import { GatePalette } from '../components/GatePalette';
import { CircuitToolbar } from '../components/CircuitToolbar';
import { CircuitGrid } from '../components/CircuitGrid';
import { ResultsPanel } from '../components/ResultsPanel';
import { SaveLoadModal } from '../components/SaveLoadModal';
import { useToast } from '../components/Toast';
import { gridToCircuit, circuitToGrid } from '../utils/circuitSerializer';
import { api } from '../services/api';

export const Simulator = ({
  circuitData,
  onCircuitChange,
  numQubits,
  setNumQubits,
  maxQubits = 4,
  onNavigate,
  onOpenAnalyze,
  onOpenOptimize,
  onOpenMatrix,
}) => {
  const { showToast } = useToast();

  const [grid, setGrid] = useState(() => {
    return circuitToGrid(circuitData || { num_qubits: numQubits, operations: [] }, 10).grid;
  });

  const [selectedGate, setSelectedGate] = useState(null);
  const [shots, setShots] = useState('1000');
  const [seed, setSeed] = useState('');
  const [includeHistory, setIncludeHistory] = useState(false);
  const [isSimulating, setIsSimulating] = useState(false);
  const [simulationResults, setSimulationResults] = useState(null);
  const [matrixData, setMatrixData] = useState(null);

  // Persistence Modals
  const [saveModalOpen, setSaveModalOpen] = useState(false);
  const [loadModalOpen, setLoadModalOpen] = useState(false);

  // Undo / Redo history stacks
  const historyStackRef = useRef([]);
  const redoStackRef = useRef([]);
  const [canUndo, setCanUndo] = useState(false);
  const [canRedo, setCanRedo] = useState(false);

  // Re-sync when external circuitData changes (e.g. from preset loader)
  useEffect(() => {
    if (circuitData) {
      const { grid: newGrid, numQubits: newNumQ } = circuitToGrid(circuitData, Math.max(10, grid.length));
      setGrid(newGrid);
      if (newNumQ !== numQubits) {
        setNumQubits(newNumQ);
      }
    }
  }, [circuitData]);

  // Keep parent circuitData in sync
  const updateGridState = (newGrid, pushHistory = true) => {
    if (pushHistory) {
      historyStackRef.current.push({
        grid: grid.map((col) => [...col]),
        numQubits,
      });
      redoStackRef.current = [];
      setCanUndo(true);
      setCanRedo(false);
    }

    setGrid(newGrid);
    const canonical = gridToCircuit(numQubits, newGrid);
    onCircuitChange(canonical);
  };

  const handleUpdateQubits = (newCount) => {
    historyStackRef.current.push({
      grid: grid.map((col) => [...col]),
      numQubits,
    });
    redoStackRef.current = [];
    setCanUndo(true);
    setCanRedo(false);

    setNumQubits(newCount);
    // Resize rows in current grid
    const resizedGrid = grid.map((col) => {
      const newCol = Array(newCount).fill(null);
      for (let q = 0; q < Math.min(col.length, newCount); q++) {
        newCol[q] = col[q];
      }
      return newCol;
    });

    setGrid(resizedGrid);
    const canonical = gridToCircuit(newCount, resizedGrid);
    onCircuitChange(canonical);
    setSimulationResults(null);
    setMatrixData(null);
  };

  const handleAddStep = () => {
    const newGrid = [...grid, Array(numQubits).fill(null)];
    updateGridState(newGrid);
  };

  const handleRemoveStep = () => {
    if (grid.length <= 4) return;
    const newGrid = grid.slice(0, grid.length - 1);
    updateGridState(newGrid);
  };

  const handleUndo = () => {
    if (historyStackRef.current.length === 0) return;
    const prev = historyStackRef.current.pop();
    redoStackRef.current.push({
      grid: grid.map((col) => [...col]),
      numQubits,
    });
    setGrid(prev.grid);
    setNumQubits(prev.numQubits);
    onCircuitChange(gridToCircuit(prev.numQubits, prev.grid));
    setCanUndo(historyStackRef.current.length > 0);
    setCanRedo(true);
  };

  const handleRedo = () => {
    if (redoStackRef.current.length === 0) return;
    const next = redoStackRef.current.pop();
    historyStackRef.current.push({
      grid: grid.map((col) => [...col]),
      numQubits,
    });
    setGrid(next.grid);
    setNumQubits(next.numQubits);
    onCircuitChange(gridToCircuit(next.numQubits, next.grid));
    setCanUndo(true);
    setCanRedo(redoStackRef.current.length > 0);
  };

  const handleClearCircuit = () => {
    const emptyGrid = Array.from({ length: 10 }, () => Array(numQubits).fill(null));
    updateGridState(emptyGrid);
    setSimulationResults(null);
    setMatrixData(null);
    showToast('Circuit cleared', 'info');
  };

  // Run simulation against Flask backend
  const handleRunSimulation = async () => {
    const circuit = gridToCircuit(numQubits, grid);
    if (!circuit.operations || circuit.operations.length === 0) {
      showToast('Add at least one quantum gate before simulating.', 'warning');
      return;
    }

    setIsSimulating(true);

    try {
      // 1. Simulate statevector and measurement counts
      const simRes = await api.simulateCircuit(circuit, {
        shots,
        seed,
        include_history: includeHistory,
      });

      if (simRes && simRes.data) {
        setSimulationResults(simRes.data);
        const matrixObj = simRes.data.unitary_matrix || simRes.data.unitaryMatrix;
        if (matrixObj) {
          setMatrixData(matrixObj);
        }
      }

      // Also call calculateMatrix endpoint for fallback or standalone update
      try {
        const matRes = await api.calculateMatrix(circuit);
        if (matRes && matRes.data) {
          setMatrixData(matRes.data);
        }
      } catch (matErr) {
        console.warn('Matrix calculation note:', matErr);
      }

      if (simRes && simRes.data) {
        showToast('Quantum simulation completed successfully!', 'success');
      }
    } catch (err) {
      showToast(err.message || 'Simulation failed', 'error');
    } finally {
      setIsSimulating(false);
    }
  };

  const handleSaveBackend = async (filename) => {
    const circuit = gridToCircuit(numQubits, grid);
    return api.saveCircuit(circuit, filename);
  };

  const handleLoadBackend = async (filename) => {
    const res = await api.loadCircuit(filename);
    if (res && res.data && res.data.circuit) {
      const loaded = res.data.circuit;
      onCircuitChange(loaded);
      const { grid: newGrid, numQubits: newQ } = circuitToGrid(loaded, 10);
      setGrid(newGrid);
      setNumQubits(newQ);
      setSimulationResults(null);
      setMatrixData(null);
    }
  };

  const handleLoadLocalCircuit = (loadedCircuit) => {
    onCircuitChange(loadedCircuit);
    const { grid: newGrid, numQubits: newQ } = circuitToGrid(loadedCircuit, 10);
    setGrid(newGrid);
    setNumQubits(newQ);
    setSimulationResults(null);
    setMatrixData(null);
  };

  return (
    <div className="simulator-page-container">
      <div className="simulator-workspace-layout">
        {/* Left: Gate Palette */}
        <GatePalette
          selectedGate={selectedGate}
          onSelectGate={setSelectedGate}
        />

        {/* Center & Right: Circuit Workspace & Results */}
        <main className="simulator-main-content">
          {/* Top Controls Toolbar */}
          <CircuitToolbar
            numQubits={numQubits}
            maxQubits={maxQubits}
            onUpdateQubits={handleUpdateQubits}
            onRunSimulation={handleRunSimulation}
            isSimulating={isSimulating}
            shots={shots}
            setShots={setShots}
            seed={seed}
            setSeed={setSeed}
            includeHistory={includeHistory}
            setIncludeHistory={setIncludeHistory}
            onUndo={handleUndo}
            onRedo={handleRedo}
            canUndo={canUndo}
            canRedo={canRedo}
            onClearCircuit={handleClearCircuit}
            onOpenSaveModal={() => setSaveModalOpen(true)}
            onOpenLoadModal={() => setLoadModalOpen(true)}
            onOpenAnalyze={onOpenAnalyze}
            onOpenOptimize={onOpenOptimize}
            onOpenMatrix={onOpenMatrix}
            onAddStep={handleAddStep}
            onRemoveStep={handleRemoveStep}
            stepCount={grid.length}
          />

          {/* Interactive Circuit Grid */}
          <CircuitGrid
            numQubits={numQubits}
            grid={grid}
            onGridChange={(newGrid) => updateGridState(newGrid, true)}
            selectedGate={selectedGate}
            onClearSelectedGate={() => setSelectedGate(null)}
            onAddStep={handleAddStep}
            onRemoveStep={handleRemoveStep}
          />

          {/* Simulation Results Dashboard */}
          <ResultsPanel
            simulationResults={simulationResults}
            matrixData={matrixData}
            isSimulating={isSimulating}
            numQubits={numQubits}
          />
        </main>
      </div>

      {/* Save Modal */}
      <SaveLoadModal
        isOpen={saveModalOpen}
        mode="save"
        onClose={() => setSaveModalOpen(false)}
        circuitData={gridToCircuit(numQubits, grid)}
        onSaveBackend={handleSaveBackend}
      />

      {/* Load Modal */}
      <SaveLoadModal
        isOpen={loadModalOpen}
        mode="load"
        onClose={() => setLoadModalOpen(false)}
        onLoadBackend={handleLoadBackend}
        onLoadLocalCircuit={handleLoadLocalCircuit}
      />

      <style>{`
        .simulator-page-container {
          padding: 16px 24px 32px 24px;
          min-height: calc(100vh - var(--header-height));
        }

        .simulator-workspace-layout {
          display: flex;
          gap: 16px;
          align-items: flex-start;
        }

        .simulator-main-content {
          flex: 1;
          display: flex;
          flex-direction: column;
          gap: 16px;
          min-width: 0;
        }

        @media (max-width: 960px) {
          .simulator-workspace-layout {
            flex-direction: column;
          }
          .gate-palette-container {
            width: 100% !important;
            max-height: 240px;
          }
        }
      `}</style>
    </div>
  );
};
