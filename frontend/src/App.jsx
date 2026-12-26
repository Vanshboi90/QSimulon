import React, { useState, useEffect, useCallback } from 'react';
import { Navbar } from './components/Navbar';
import { ToastProvider, useToast } from './components/Toast';
import { Home } from './pages/Home';
import { Simulator } from './pages/Simulator';
import { CircuitHealth } from './components/CircuitHealth';
import { OptimizationPanel } from './components/OptimizationPanel';
import { MatrixViewer } from './components/MatrixViewer';
import { CodeExport } from './components/CodeExport';
import { About } from './pages/About';
import { Documentation } from './pages/Documentation';
import { PRESET_CIRCUITS } from './utils/presets';
import { api } from './services/api';
import { AlertCircle, RefreshCw, Sparkles, Cpu } from 'lucide-react';

const QuantumSimApp = () => {
  const { showToast } = useToast();

  const [currentPage, setCurrentPage] = useState('simulator');
  const [theme, setTheme] = useState(() => localStorage.getItem('qsimulon_theme') || 'light');
  const [backendStatus, setBackendStatus] = useState('checking'); // 'connected' | 'offline' | 'checking'
  const [backendInfo, setBackendInfo] = useState({});

  // Shared Quantum Circuit State (Default 2-Qubit Bell Pair)
  const [numQubits, setNumQubits] = useState(2);
  const [circuitData, setCircuitData] = useState(() => PRESET_CIRCUITS[0].circuit);

  // Health analysis state
  const [healthReport, setHealthReport] = useState(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [useAi, setUseAi] = useState(false);

  // Optimization state
  const [optimizationResult, setOptimizationResult] = useState(null);
  const [isOptimizing, setIsOptimizing] = useState(false);

  // Matrix state
  const [matrixData, setMatrixData] = useState(null);
  const [isMatrixLoading, setIsMatrixLoading] = useState(false);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem('qsimulon_theme', theme);
  }, [theme]);

  const toggleTheme = () => setTheme((prev) => (prev === 'light' ? 'dark' : 'light'));

  // 1. Health check on load and periodic ping
  const checkBackendHealth = useCallback(async () => {
    setBackendStatus('checking');
    try {
      const res = await api.checkHealth();
      if (res && res.success && res.data) {
        setBackendStatus('connected');
        setBackendInfo(res.data);
      } else {
        setBackendStatus('offline');
      }
    } catch (err) {
      setBackendStatus('offline');
    }
  }, []);

  useEffect(() => {
    checkBackendHealth();
    const interval = setInterval(checkBackendHealth, 15000);
    return () => clearInterval(interval);
  }, [checkBackendHealth]);

  // Load Preset Circuit
  const handleLoadPreset = (preset) => {
    setCircuitData(preset.circuit);
    setNumQubits(preset.circuit.num_qubits || 2);
    setHealthReport(null);
    setOptimizationResult(null);
    setMatrixData(null);
    showToast(`Loaded "${preset.title}" preset!`, 'success');
  };

  // Run AI / Rule Health Analysis
  const handleRunAnalysis = async (enableAi = false) => {
    if (!circuitData) return;
    setIsAnalyzing(true);
    try {
      const res = await api.analyzeCircuit(circuitData, enableAi);
      if (res && res.data) {
        setHealthReport(res.data);
        showToast('Circuit health analysis generated!', 'success');
      }
    } catch (err) {
      showToast(`Health Analysis unavailable: ${err.message}`, 'error');
    } finally {
      setIsAnalyzing(false);
    }
  };

  // Run Optimizer Passes
  const handleRunOptimization = async () => {
    if (!circuitData) return;
    setIsOptimizing(true);
    try {
      const res = await api.optimizeCircuit(circuitData);
      if (res && res.data) {
        setOptimizationResult(res.data);
        showToast('Circuit optimization calculated!', 'success');
      }
    } catch (err) {
      showToast(`Optimization failed: ${err.message}`, 'error');
    } finally {
      setIsOptimizing(false);
    }
  };

  // Calculate Unitary Matrix
  const handleCalculateMatrix = async () => {
    if (!circuitData) return;
    setIsMatrixLoading(true);
    try {
      const res = await api.calculateMatrix(circuitData);
      if (res && res.data) {
        setMatrixData(res.data);
      }
    } catch (err) {
      showToast(`Matrix calculation failed: ${err.message}`, 'error');
    } finally {
      setIsMatrixLoading(false);
    }
  };

  // When switching to analyze / optimize / matrix page, fetch if not already loaded
  const handleOpenAnalyze = () => {
    setCurrentPage('health');
    if (!healthReport) handleRunAnalysis(useAi);
  };

  const handleOpenOptimize = () => {
    setCurrentPage('optimizer');
    if (!optimizationResult) handleRunOptimization();
  };

  const handleOpenMatrix = () => {
    setCurrentPage('matrix');
    if (!matrixData) handleCalculateMatrix();
  };

  return (
    <div className="app-layout">
      {/* Top Navbar */}
      <Navbar
        currentPage={currentPage}
        setCurrentPage={setCurrentPage}
        backendStatus={backendStatus}
        backendInfo={backendInfo}
        checkBackendHealth={checkBackendHealth}
        onLoadPreset={handleLoadPreset}
        theme={theme}
        onToggleTheme={toggleTheme}
      />

      {/* Backend Offline Warning Banner */}
      {backendStatus === 'offline' && (
        <div className="offline-warning-banner animate-fade-in">
          <div className="banner-content">
            <AlertCircle size={18} className="text-rose-400" />
            <span>
              <strong>Flask Backend Offline:</strong> Unable to connect to <code>http://127.0.0.1:5000</code>. 
              Start the server using <code>python -m simulator.server</code> to enable quantum simulation, AI health reports, and persistence.
            </span>
          </div>
          <button className="btn-secondary btn-sm" onClick={checkBackendHealth}>
            <RefreshCw size={13} />
            <span>Retry Connection</span>
          </button>
        </div>
      )}

      {/* Main Pages */}
      <div className="page-content-wrapper animate-fade-in">
        {currentPage === 'home' && (
          <Home onNavigate={setCurrentPage} onLoadPreset={handleLoadPreset} />
        )}

        {currentPage === 'simulator' && (
          <Simulator
            circuitData={circuitData}
            onCircuitChange={setCircuitData}
            numQubits={numQubits}
            setNumQubits={setNumQubits}
            maxQubits={backendInfo.max_qubits || 4}
            onNavigate={setCurrentPage}
            onOpenAnalyze={handleOpenAnalyze}
            onOpenOptimize={handleOpenOptimize}
            onOpenMatrix={handleOpenMatrix}
          />
        )}

        {currentPage === 'health' && (
          <div className="page-standard-container">
            <div className="page-standard-header">
              <h2>AI Circuit Health & Diagnostics</h2>
              <p>Comprehensive health assessment combining structural rule invariants with AI-assisted insights.</p>
            </div>
            <CircuitHealth
              healthReport={healthReport}
              isLoading={isAnalyzing}
              onRunAnalysis={handleRunAnalysis}
              useAi={useAi}
              setUseAi={setUseAi}
            />
          </div>
        )}

        {currentPage === 'optimizer' && (
          <div className="page-standard-container">
            <div className="page-standard-header">
              <h2>Quantum Circuit Optimizer</h2>
              <p>Multi-pass circuit simplification targeting depth reduction, identity cancellation, and rotation merging.</p>
            </div>
            <OptimizationPanel
              optimizationResult={optimizationResult}
              isLoading={isOptimizing}
              onRunOptimization={handleRunOptimization}
              onApplyOptimization={(optCircuit) => {
                setCircuitData(optCircuit);
                setNumQubits(optCircuit.num_qubits || numQubits);
                setCurrentPage('simulator');
              }}
            />
          </div>
        )}

        {currentPage === 'matrix' && (
          <div className="page-standard-container">
            <div className="page-standard-header">
              <h2>Unitary Transformation Matrix</h2>
              <p>Exact 2ⁿ × 2ⁿ unitary matrix representation of the current circuit transformation.</p>
            </div>
            <MatrixViewer matrixData={matrixData} numQubits={numQubits} />
          </div>
        )}

        {currentPage === 'code' && (
          <div className="page-standard-container">
            <div className="page-standard-header">
              <h2>Export & Code Generation</h2>
              <p>Export your visual quantum circuit to Qiskit Python, QuantumSim native DSL, OpenQASM 2.0, or JSON.</p>
            </div>
            <CodeExport circuitData={circuitData} />
          </div>
        )}

        {currentPage === 'about' && <About />}

        {currentPage === 'docs' && <Documentation />}
      </div>

      <style>{`
        .app-layout {
          min-height: 100vh;
          display: flex;
          flex-direction: column;
        }

        .offline-warning-banner {
          background: #fef2f2;
          border-bottom: 1px solid #fecaca;
          padding: 10px 24px;
          display: flex;
          align-items: center;
          justify-content: space-between;
          font-size: 13px;
          color: #991b1b;
          flex-wrap: wrap;
          gap: 12px;
        }

        .banner-content {
          display: flex;
          align-items: center;
          gap: 10px;
        }

        .offline-warning-banner code {
          background: #fee2e2;
          padding: 2px 6px;
          border-radius: 4px;
          color: #7f1d1d;
          font-family: var(--font-mono);
          font-size: 12px;
        }

        .page-content-wrapper {
          flex: 1;
        }

        .page-standard-container {
          padding: 24px;
          max-width: 1100px;
          margin: 0 auto;
          display: flex;
          flex-direction: column;
          gap: 20px;
        }

        .page-standard-header h2 {
          font-size: 24px;
          font-weight: 800;
        }

        .page-standard-header p {
          font-size: 14px;
          color: var(--text-secondary);
          margin-top: 4px;
        }
      `}</style>
    </div>
  );
};

export default function App() {
  return (
    <ToastProvider>
      <QuantumSimApp />
    </ToastProvider>
  );
}
