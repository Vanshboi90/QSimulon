import React from 'react';
import { 
  Atom, 
  Cpu, 
  Sparkles, 
  Zap, 
  Grid, 
  Code2, 
  ArrowRight, 
  Play, 
  Layers, 
  Compass, 
  ShieldCheck, 
  Activity,
  CheckCircle2
} from 'lucide-react';
import { PRESET_CIRCUITS } from '../utils/presets';

export const Home = ({ onNavigate, onLoadPreset }) => {
  return (
    <div className="home-container">
      {/* Hero Section */}
      <section className="hero-section">

        <h1 className="hero-title animate-fade-in">
          Qsimulon
          <span className="hero-gradient-text"> AI-Assisted Quantum Circuit Simulator</span>
        </h1>

        <p className="hero-subtitle animate-fade-in">
          Build, simulate, visualize, analyze, and optimize quantum circuits in an interactive, 
          state-of-the-art quantum environment backed by a verified NumPy linear-algebra statevector engine.
        </p>

        <div className="hero-cta-group animate-fade-in">
          <button className="btn-primary btn-lg" onClick={() => onNavigate('simulator')}>
            <Play size={18} fill="currentColor" />
            <span>Launch Simulator</span>
            <ArrowRight size={18} />
          </button>
        </div>

        {/* Hero Interactive Circuit Graphic Preview */}
        <div className="hero-circuit-preview glass-card-glow animate-fade-in">
          <div className="preview-top-bar">
            <div className="dot-group">
              <span className="preview-dot red" />
              <span className="preview-dot yellow" />
              <span className="preview-dot green" />
            </div>
            <div className="preview-title">Quantum Circuit: 2-Qubit Bell State (|Φ⁺⟩)</div>
            <span className="badge badge-cyan">Entangled</span>
          </div>

          <div className="preview-circuit-wires">
            <div className="preview-wire-row">
              <span className="p-qubit-tag">q0</span>
              <div className="p-wire-line">
                <span className="p-gate p-gate-cyan">H</span>
                <span className="p-ctrl-dot" />
              </div>
            </div>
            <div className="preview-wire-row">
              <span className="p-qubit-tag">q1</span>
              <div className="p-wire-line">
                <span className="p-gate p-gate-empty" />
                <span className="p-target-box">⊕</span>
              </div>
            </div>
          </div>

          <div className="preview-result-strip">
            <span className="p-ket">|00⟩: 50.0%</span>
            <span className="p-ket">|01⟩: 0.0%</span>
            <span className="p-ket">|10⟩: 0.0%</span>
            <span className="p-ket">|11⟩: 50.0%</span>
          </div>
        </div>
      </section>

      {/* Feature Cards Grid */}
      <section className="features-section">
        <div className="section-header">
          <span className="section-eyebrow">Key Capabilities</span>
          <h2 className="section-heading">Engineered for Rigorous Quantum Exploration</h2>
          <p className="section-subtext">Everything you need to create, diagnose, and simulate quantum algorithms.</p>
        </div>

        <div className="features-grid">
          <div className="feature-card glass-card" onClick={() => onNavigate('simulator')}>
            <div className="feature-icon-box cyan">
              <Cpu size={24} />
            </div>
            <h3 className="feature-title">Interactive Circuit Builder</h3>
            <p className="feature-desc">
              Multi-wire drag-and-drop circuit canvas supporting 1 to 4 qubits, single-qubit unitaries, 
              controlled gates (CNOT, CZ, CCX, CSWAP), and parameterized rotations with interactive parameter dialogues.
            </p>
            <span className="feature-action-link">Open Workspace &rarr;</span>
          </div>

          <div className="feature-card glass-card" onClick={() => onNavigate('simulator')}>
            <div className="feature-icon-box blue">
              <Activity size={24} />
            </div>
            <h3 className="feature-title">NumPy Quantum Simulation</h3>
            <p className="feature-desc">
              High-precision dense statevector evolution calculating 2ⁿ complex amplitudes, theoretical 
              probabilities, exact unitary matrices, and Born-rule shot sampling with custom seed options.
            </p>
            <span className="feature-action-link">Run Simulation &rarr;</span>
          </div>

          <div className="feature-card glass-card" onClick={() => onNavigate('health')}>
            <div className="feature-icon-box purple">
              <Sparkles size={24} />
            </div>
            <h3 className="feature-title">AI Circuit Health & Diagnostics</h3>
            <p className="feature-desc">
              Deterministic rule engine combined with optional LLM integration providing a 0–100 health score, 
              structural defect discovery, depth profiling, qubit utilization analysis, and actionable advice.
            </p>
            <span className="feature-action-link">Inspect Health &rarr;</span>
          </div>

          <div className="feature-card glass-card" onClick={() => onNavigate('optimizer')}>
            <div className="feature-icon-box amber">
              <Zap size={24} />
            </div>
            <h3 className="feature-title">Circuit Optimization Passes</h3>
            <p className="feature-desc">
              Automatic simplification passes including identity gate removal, self-inverse gate cancellation 
              (H·H &rarr; I, X·X &rarr; I), and continuous rotation angle merging with one-click workspace application.
            </p>
            <span className="feature-action-link">Optimize Circuits &rarr;</span>
          </div>

          <div className="feature-card glass-card" onClick={() => onNavigate('simulator')}>
            <div className="feature-icon-box green">
              <Compass size={24} />
            </div>
            <h3 className="feature-title">3D Bloch Sphere Projections</h3>
            <p className="feature-desc">
              Interactive 3D Bloch sphere projections computing reduced density matrix coordinates, 
              spherical angles (θ, ϕ), and purity |r| to inspect superposition and entanglement.
            </p>
            <span className="feature-action-link">View 3D Spheres &rarr;</span>
          </div>

          <div className="feature-card glass-card" onClick={() => onNavigate('code')}>
            <div className="feature-icon-box pink">
              <Code2 size={24} />
            </div>
            <h3 className="feature-title">Code Export & Persistence</h3>
            <p className="feature-desc">
              Export circuits directly to executable Qiskit Python, QuantumSim native DSL, OpenQASM 2.0, 
              or JSON. Save and load circuits to backend server persistence with path-traversal security.
            </p>
            <span className="feature-action-link">Export Code &rarr;</span>
          </div>
        </div>
      </section>

      {/* Preset Circuits Quick Launcher */}
      <section className="presets-section">
        <div className="section-header">
          <span className="section-eyebrow">Ready-To-Run Presets</span>
          <h2 className="section-heading">Explore Classical Quantum Algorithms</h2>
          <p className="section-subtext">Load verified quantum circuits with one click.</p>
        </div>

        <div className="preset-cards-grid">
          {PRESET_CIRCUITS.slice(0, 4).map((preset) => (
            <div key={preset.id} className="preset-card glass-card">
              <div className="preset-card-top">
                <span className="badge badge-purple">{preset.category}</span>
                <span className="qubit-badge">{preset.circuit.num_qubits} Qubits</span>
              </div>
              <h3 className="preset-card-title">{preset.title}</h3>
              <p className="preset-card-desc">{preset.description}</p>
              <button
                className="btn-primary btn-sm"
                onClick={() => {
                  onLoadPreset(preset);
                  onNavigate('simulator');
                }}
              >
                <Play size={13} fill="currentColor" />
                <span>Load in Simulator</span>
              </button>
            </div>
          ))}
        </div>
      </section>

      <style>{`
        .home-container {
          display: flex;
          flex-direction: column;
          gap: 64px;
          padding: 32px 24px 64px 24px;
          max-width: 1200px;
          margin: 0 auto;
        }

        .hero-section {
          display: flex;
          flex-direction: column;
          align-items: center;
          text-align: center;
          padding: 48px 0 24px 0;
          gap: 20px;
        }

        .hero-badge {
          display: inline-flex;
          align-items: center;
          gap: 8px;
          padding: 6px 16px;
          border-radius: var(--radius-full);
          background: rgba(0, 242, 254, 0.08);
          border: 1px solid rgba(0, 242, 254, 0.25);
          color: var(--cyan-400);
          font-size: 13px;
          font-weight: 600;
        }

        .hero-title {
          font-size: clamp(32px, 5vw, 56px);
          font-weight: 900;
          letter-spacing: -0.03em;
          line-height: 1.1;
          max-width: 900px;
        }

        .hero-gradient-text {
          display: block;
          background: linear-gradient(135deg, #00f2fe 0%, #a855f7 50%, #f43f5e 100%);
          -webkit-background-clip: text;
          -webkit-text-fill-color: transparent;
          margin-top: 6px;
        }

        .hero-subtitle {
          font-size: clamp(15px, 2vw, 18px);
          color: var(--text-secondary);
          max-width: 720px;
          line-height: 1.6;
        }

        .hero-cta-group {
          display: flex;
          align-items: center;
          gap: 16px;
          margin-top: 12px;
          flex-wrap: wrap;
          justify-content: center;
        }

        .btn-lg {
          padding: 13px 28px;
          font-size: 15px;
          font-weight: 700;
        }

        .hero-circuit-preview {
          margin-top: 36px;
          width: 100%;
          max-width: 580px;
          padding: 18px;
          border-radius: var(--radius-lg);
          display: flex;
          flex-direction: column;
          gap: 16px;
          background: rgba(12, 17, 36, 0.85);
        }

        .preview-top-bar {
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding-bottom: 10px;
          border-bottom: 1px solid var(--border-subtle);
        }

        .dot-group {
          display: flex;
          gap: 6px;
        }

        .preview-dot {
          width: 10px;
          height: 10px;
          border-radius: 50%;
        }

        .preview-dot.red { background: #f43f5e; }
        .preview-dot.yellow { background: #fbbf24; }
        .preview-dot.green { background: #4ade80; }

        .preview-title {
          font-size: 13px;
          font-weight: 600;
          color: var(--text-secondary);
        }

        .preview-circuit-wires {
          display: flex;
          flex-direction: column;
          gap: 16px;
          padding: 12px 10px;
        }

        .preview-wire-row {
          display: flex;
          align-items: center;
          gap: 14px;
        }

        .p-qubit-tag {
          font-family: var(--font-mono);
          font-size: 13px;
          font-weight: 700;
          color: var(--cyan-400);
          width: 24px;
        }

        .p-wire-line {
          flex: 1;
          height: 2px;
          background: linear-gradient(90deg, rgba(0, 242, 254, 0.4), rgba(168, 85, 247, 0.4));
          display: flex;
          align-items: center;
          justify-content: space-around;
          position: relative;
        }

        .p-gate {
          width: 34px;
          height: 34px;
          border-radius: 6px;
          display: flex;
          align-items: center;
          justify-content: center;
          font-family: var(--font-mono);
          font-weight: 700;
          font-size: 13px;
          box-shadow: 0 4px 10px rgba(0, 0, 0, 0.4);
        }

        .p-gate-cyan {
          background: linear-gradient(135deg, #1b264f 0%, #0d1532 100%);
          border: 1px solid var(--cyan-400);
          color: var(--cyan-400);
        }

        .p-gate-empty {
          opacity: 0;
        }

        .p-ctrl-dot {
          width: 14px;
          height: 14px;
          border-radius: 50%;
          background: var(--cyan-400);
          box-shadow: 0 0 10px rgba(0, 242, 254, 0.8);
        }

        .p-target-box {
          width: 34px;
          height: 34px;
          border-radius: 6px;
          background: linear-gradient(135deg, #1b264f 0%, #0d1532 100%);
          border: 1px solid var(--cyan-400);
          color: var(--cyan-400);
          display: flex;
          align-items: center;
          justify-content: center;
          font-size: 18px;
          font-weight: 700;
        }

        .preview-result-strip {
          display: flex;
          align-items: center;
          justify-content: space-around;
          padding: 8px;
          background: rgba(255, 255, 255, 0.03);
          border-radius: var(--radius-sm);
          font-family: var(--font-mono);
          font-size: 12px;
          color: var(--cyan-400);
          font-weight: 600;
        }

        .features-section, .presets-section {
          display: flex;
          flex-direction: column;
          gap: 32px;
        }

        .section-header {
          display: flex;
          flex-direction: column;
          align-items: center;
          text-align: center;
          gap: 8px;
        }

        .section-eyebrow {
          font-size: 12px;
          font-weight: 700;
          text-transform: uppercase;
          letter-spacing: 0.1em;
          color: var(--cyan-400);
        }

        .section-heading {
          font-size: clamp(24px, 3.5vw, 36px);
          font-weight: 800;
          letter-spacing: -0.02em;
        }

        .section-subtext {
          font-size: 15px;
          color: var(--text-secondary);
        }

        .features-grid {
          display: grid;
          grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
          gap: 20px;
        }

        .feature-card {
          padding: 24px;
          display: flex;
          flex-direction: column;
          gap: 14px;
          cursor: pointer;
          transition: all var(--transition-normal);
        }

        .feature-card:hover {
          transform: translateY(-4px);
          border-color: var(--cyan-400);
          box-shadow: 0 12px 30px rgba(0, 0, 0, 0.5), 0 0 20px rgba(0, 242, 254, 0.15);
        }

        .feature-icon-box {
          width: 48px;
          height: 48px;
          border-radius: var(--radius-md);
          display: flex;
          align-items: center;
          justify-content: center;
        }

        .feature-icon-box.cyan { background: rgba(0, 242, 254, 0.12); color: var(--cyan-400); border: 1px solid rgba(0, 242, 254, 0.3); }
        .feature-icon-box.blue { background: rgba(37, 99, 235, 0.12); color: var(--blue-400); border: 1px solid rgba(37, 99, 235, 0.3); }
        .feature-icon-box.purple { background: rgba(168, 85, 247, 0.12); color: var(--purple-400); border: 1px solid rgba(168, 85, 247, 0.3); }
        .feature-icon-box.amber { background: rgba(251, 191, 36, 0.12); color: var(--amber-400); border: 1px solid rgba(251, 191, 36, 0.3); }
        .feature-icon-box.green { background: rgba(74, 222, 128, 0.12); color: var(--green-400); border: 1px solid rgba(74, 222, 128, 0.3); }
        .feature-icon-box.pink { background: rgba(244, 63, 94, 0.12); color: var(--rose-400); border: 1px solid rgba(244, 63, 94, 0.3); }

        .feature-title {
          font-size: 18px;
          font-weight: 700;
        }

        .feature-desc {
          font-size: 13.5px;
          color: var(--text-secondary);
          line-height: 1.55;
        }

        .feature-action-link {
          font-size: 13px;
          font-weight: 600;
          color: var(--cyan-400);
          margin-top: auto;
        }

        .preset-cards-grid {
          display: grid;
          grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
          gap: 18px;
        }

        .preset-card {
          padding: 20px;
          display: flex;
          flex-direction: column;
          gap: 12px;
        }

        .preset-card-top {
          display: flex;
          align-items: center;
          justify-content: space-between;
        }

        .preset-card-title {
          font-size: 16px;
          font-weight: 700;
        }

        .preset-card-desc {
          font-size: 13px;
          color: var(--text-secondary);
          line-height: 1.45;
          flex: 1;
        }
      `}</style>
    </div>
  );
};
