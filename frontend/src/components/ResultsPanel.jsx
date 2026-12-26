import React, { useState } from 'react';
import { StateVector } from './StateVector';
import { ProbabilityChart } from './ProbabilityChart';
import { MeasurementHistogram } from './MeasurementHistogram';
import { BlochSphere } from './BlochSphere';
import { MatrixViewer } from './MatrixViewer';
import { 
  Activity, 
  BarChart3, 
  Target, 
  Compass, 
  Grid, 
  History, 
  Clock, 
  Zap, 
  CheckCircle2,
  ChevronLeft,
  ChevronRight
} from 'lucide-react';

export const ResultsPanel = ({
  simulationResults,
  matrixData,
  isSimulating,
  numQubits = 2,
}) => {
  const [activeTab, setActiveTab] = useState('statevector');
  const [historyStep, setHistoryStep] = useState(0);

  if (isSimulating) {
    return (
      <div className="results-panel-loading glass-card">
        <div className="simulation-pulse-loader">
          <div className="loader-ring" />
          <Activity size={28} className="animate-spin text-cyan-400" />
        </div>
        <h4>Running Quantum State Simulation...</h4>
        <p>Evolving statevector amplitudes on Python NumPy simulator engine.</p>
      </div>
    );
  }

  if (!simulationResults) {
    return (
      <div className="results-panel-empty glass-card">
        <Zap size={36} className="text-cyan-400 opacity-60" />
        <h3>Quantum Results Dashboard</h3>
        <p>Click <strong>Run Simulation</strong> in the toolbar to calculate statevectors, probabilities, measurement histograms, and 3D Bloch sphere projections.</p>
      </div>
    );
  }

  const { statevector, probabilities, counts, statistics, history, circuit_summary, bloch, state_plot } = simulationResults;
  const historyList = history || [];
  const hasHistory = historyList.length > 0;

  // Selected history step data if scrubbing history
  const activeHistoryEntry = hasHistory && historyStep < historyList.length ? historyList[historyStep] : null;

  return (
    <div className="results-panel-container">
      {/* Circuit Execution Summary Strip */}
      <div className="circuit-summary-strip glass-card">
        <div className="summary-stat-item">
          <span className="stat-label">Qubits</span>
          <span className="stat-val text-cyan-400">{statistics?.qubits ?? numQubits}</span>
        </div>
        <div className="summary-stat-item">
          <span className="stat-label">Gates Executed</span>
          <span className="stat-val">{circuit_summary?.total_gates ?? statistics?.total_gates ?? statistics?.totalGates ?? statistics?.num_gates ?? statistics?.gates_executed ?? 0}</span>
        </div>
        <div className="summary-stat-item">
          <span className="stat-label">Execution Time</span>
          <span className="stat-val text-purple-400">
            {statistics?.execution_time_seconds 
              ? `${(statistics.execution_time_seconds * 1000).toFixed(2)} ms` 
              : '< 1 ms'}
          </span>
        </div>
        <div className="summary-stat-item">
          <span className="stat-label">State Purity</span>
          <span className="stat-val text-green-400">{statistics?.purity?.toFixed(4) ?? '1.0000'}</span>
        </div>
        <div className="summary-stat-item">
          <span className="stat-label">Dominant Basis State</span>
          <span className="stat-val text-amber-400">|{statistics?.dominant_state ?? '00'}⟩</span>
        </div>
      </div>

      {/* Tabs Header */}
      <div className="results-tabs-bar glass-card">
        <div className="tabs-list">
          <button
            className={`tab-btn ${activeTab === 'statevector' ? 'active' : ''}`}
            onClick={() => setActiveTab('statevector')}
          >
            <Activity size={15} />
            <span>Statevector & Probabilities</span>
          </button>

          <button
            className={`tab-btn ${activeTab === 'histogram' ? 'active' : ''}`}
            onClick={() => setActiveTab('histogram')}
          >
            <Target size={15} />
            <span>Measurement Histogram</span>
          </button>

          <button
            className={`tab-btn ${activeTab === 'bloch' ? 'active' : ''}`}
            onClick={() => setActiveTab('bloch')}
          >
            <Compass size={15} />
            <span>3D Bloch Sphere</span>
          </button>

          <button
            className={`tab-btn ${activeTab === 'matrix' ? 'active' : ''}`}
            onClick={() => setActiveTab('matrix')}
          >
            <Grid size={15} />
            <span>Unitary Matrix</span>
          </button>

          {hasHistory && (
            <button
              className={`tab-btn ${activeTab === 'history' ? 'active' : ''}`}
              onClick={() => setActiveTab('history')}
            >
              <History size={15} />
              <span>Step History ({historyList.length})</span>
            </button>
          )}
        </div>
      </div>

      {/* Tab Content Panels */}
      <div className="results-tab-content animate-fade-in">
        {activeTab === 'statevector' && (
          <div className="statevector-grid-layout">
            <StateVector 
              statevector={statevector} 
              statePlot={state_plot}
              probabilities={probabilities} 
              numQubits={numQubits} 
            />
            <ProbabilityChart 
              probabilities={probabilities} 
              numQubits={numQubits} 
            />
          </div>
        )}

        {activeTab === 'histogram' && (
          <MeasurementHistogram 
            counts={counts} 
            shots={simulationResults.shots || 1000} 
          />
        )}

        {activeTab === 'bloch' && (
          <BlochSphere 
            blochData={bloch} 
            numQubits={numQubits} 
          />
        )}

        {activeTab === 'matrix' && (
          <MatrixViewer 
            matrixData={matrixData || simulationResults?.unitary_matrix || simulationResults?.unitaryMatrix} 
            numQubits={numQubits} 
          />
        )}

        {activeTab === 'history' && hasHistory && (
          <div className="history-stepper-card glass-card">
            <div className="history-controls-header">
              <div className="history-title-group">
                <History size={18} className="text-cyan-400" />
                <h3>Circuit Evolution Stepper</h3>
              </div>

              <div className="history-step-navigator">
                <button
                  className="btn-icon"
                  onClick={() => setHistoryStep((prev) => Math.max(0, prev - 1))}
                  disabled={historyStep <= 0}
                  title="Previous step"
                >
                  <ChevronLeft size={16} />
                </button>
                <span className="history-step-display">
                  Step {historyStep + 1} of {historyList.length}
                </span>
                <button
                  className="btn-icon"
                  onClick={() => setHistoryStep((prev) => Math.min(historyList.length - 1, prev + 1))}
                  disabled={historyStep >= historyList.length - 1}
                  title="Next step"
                >
                  <ChevronRight size={16} />
                </button>
              </div>
            </div>

            {activeHistoryEntry && (
              <div className="history-entry-detail">
                <div className="entry-meta-badge">
                  <span>Gate Applied: <strong>{activeHistoryEntry.gate}</strong></span>
                  <span>Target Qubits: <strong>{activeHistoryEntry.targets?.join(', ') || '0'}</strong></span>
                  {activeHistoryEntry.controls?.length > 0 && (
                    <span>Controls: <strong>{activeHistoryEntry.controls.join(', ')}</strong></span>
                  )}
                </div>

                <StateVector
                  statevector={activeHistoryEntry.statevector}
                  probabilities={null}
                  numQubits={numQubits}
                />
              </div>
            )}
          </div>
        )}
      </div>

      <style>{`
        .results-panel-container {
          display: flex;
          flex-direction: column;
          gap: 16px;
        }

        .circuit-summary-strip {
          display: flex;
          align-items: center;
          justify-content: space-around;
          padding: 12px 20px;
          border-radius: var(--radius-lg);
          flex-wrap: wrap;
          gap: 16px;
        }

        .summary-stat-item {
          display: flex;
          flex-direction: column;
          align-items: center;
          gap: 2px;
        }

        .stat-label {
          font-size: 11px;
          font-weight: 600;
          text-transform: uppercase;
          letter-spacing: 0.05em;
          color: var(--text-muted);
        }

        .stat-val {
          font-family: var(--font-mono);
          font-size: 16px;
          font-weight: 800;
          color: var(--text-primary);
        }

        .results-tabs-bar {
          padding: 6px;
          border-radius: var(--radius-lg);
        }

        .tabs-list {
          display: flex;
          align-items: center;
          gap: 6px;
          overflow-x: auto;
        }

        .tab-btn {
          display: flex;
          align-items: center;
          gap: 8px;
          padding: 8px 16px;
          border-radius: var(--radius-md);
          font-size: 13px;
          font-weight: 600;
          color: var(--text-secondary);
          transition: all var(--transition-fast);
          white-space: nowrap;
        }

        .tab-btn:hover {
          color: var(--text-primary);
          background: rgba(255, 255, 255, 0.05);
        }

        .tab-btn.active {
          color: var(--cyan-400);
          background: rgba(0, 242, 254, 0.12);
          border: 1px solid rgba(0, 242, 254, 0.3);
          box-shadow: 0 0 14px rgba(0, 242, 254, 0.15);
        }

        .statevector-grid-layout {
          display: grid;
          grid-template-columns: 1fr 1fr;
          gap: 16px;
        }

        .results-panel-loading, .results-panel-empty {
          padding: 60px 20px;
          display: flex;
          flex-direction: column;
          align-items: center;
          justify-content: center;
          gap: 14px;
          text-align: center;
          color: var(--text-secondary);
          border-radius: var(--radius-lg);
        }

        .simulation-pulse-loader {
          position: relative;
          width: 50px;
          height: 50px;
          display: flex;
          align-items: center;
          justify-content: center;
        }

        .loader-ring {
          position: absolute;
          inset: 0;
          border-radius: 50%;
          border: 2px solid rgba(0, 242, 254, 0.3);
          border-top-color: var(--cyan-400);
          animation: spin 1s linear infinite;
        }

        .history-stepper-card {
          padding: 20px;
          display: flex;
          flex-direction: column;
          gap: 16px;
        }

        .history-controls-header {
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding-bottom: 12px;
          border-bottom: 1px solid var(--border-subtle);
        }

        .history-title-group {
          display: flex;
          align-items: center;
          gap: 8px;
        }

        .history-step-navigator {
          display: flex;
          align-items: center;
          gap: 10px;
        }

        .history-step-display {
          font-family: var(--font-mono);
          font-size: 13px;
          font-weight: 700;
          color: var(--cyan-400);
        }

        .entry-meta-badge {
          display: flex;
          align-items: center;
          gap: 16px;
          padding: 10px 16px;
          background: rgba(0, 242, 254, 0.08);
          border: 1px solid rgba(0, 242, 254, 0.2);
          border-radius: var(--radius-md);
          font-size: 13px;
          color: var(--text-primary);
        }

        @media (max-width: 1024px) {
          .statevector-grid-layout {
            grid-template-columns: 1fr;
          }
        }
      `}</style>
    </div>
  );
};
