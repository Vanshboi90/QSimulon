import React from 'react';
import { Atom, Cpu, CheckCircle2, ShieldCheck, Layers, BookOpen, Sparkles, Terminal } from 'lucide-react';

export const About = () => {
  return (
    <div className="about-page-container">
      <section className="about-hero glass-card">
        <div className="about-hero-badge">
          <Atom size={16} className="text-cyan-400" />
          <span>Academic & Research Quantum Platform</span>
        </div>
        <h1 className="about-title">About QuantumSim</h1>
        <p className="about-subtitle">
          An interactive, AI-assisted quantum circuit simulator and visual IDE designed for university 
          demonstrations, research prototyping, and intuitive quantum computing exploration.
        </p>
      </section>

      {/* System Architecture */}
      <section className="about-section glass-card">
        <div className="section-title-row">
          <Layers size={20} className="text-cyan-400" />
          <h2>System Architecture & Design</h2>
        </div>
        <p className="section-p">
          QuantumSim employs a clean separation of concerns between its modern visual IDE and its mathematical 
          simulation layer. All quantum statevector evolution, matrix transformations, and Born-rule sampling are 
          computed by a dedicated Python NumPy backend.
        </p>

        <div className="architecture-grid">
          <div className="arch-card">
            <div className="arch-header">
              <Cpu size={16} className="text-cyan-400" />
              <h4>React 18 Visual IDE</h4>
            </div>
            <p>
              Provides interactive multi-qubit circuit grid, drag-and-drop gate palette, live parameter dialogues, 
              interactive 3D Bloch sphere projections, probability charts, and measurement histograms.
            </p>
          </div>

          <div className="arch-card">
            <div className="arch-header">
              <Terminal size={16} className="text-purple-400" />
              <h4>Flask REST API</h4>
            </div>
            <p>
              Validates JSON schemas, prevents path-traversal vulnerabilities, orchestrates simulation runs, 
              handles circuit file persistence, and exposes endpoints for optimization and AI analysis.
            </p>
          </div>

          <div className="arch-card">
            <div className="arch-header">
              <Atom size={16} className="text-green-400" />
              <h4>NumPy StateVector Engine</h4>
            </div>
            <p>
              Applies 2ⁿ × 2ⁿ tensor contractions and unitary matrices directly against dense complex statevectors. 
              Supports pure states, partial trace reduced density matrices, and Born rule shot sampling.
            </p>
          </div>
        </div>
      </section>

      {/* Quantum Principles */}
      <section className="about-section glass-card">
        <div className="section-title-row">
          <Sparkles size={20} className="text-purple-400" />
          <h2>Mathematical Foundations</h2>
        </div>

        <div className="math-cards-grid">
          <div className="math-card">
            <h4>1. Superposition & Statevector</h4>
            <p>
              An n-qubit quantum state |ψ⟩ is represented as a unit vector in a 2ⁿ-dimensional Hilbert space:
            </p>
            <div className="formula-box">|ψ⟩ = ∑ αᵢ |i⟩, where ∑ |αᵢ|² = 1</div>
          </div>

          <div className="math-card">
            <h4>2. Unitary Gate Transformations</h4>
            <p>
              Quantum logic gates correspond to unitary operators U that preserve the Euclidean inner product:
            </p>
            <div className="formula-box">U†U = UU† = I, |ψ'⟩ = U|ψ⟩</div>
          </div>

          <div className="math-card">
            <h4>3. Born Rule Measurement</h4>
            <p>
              Projective measurement collapses the state into basis state |i⟩ with probability:
            </p>
            <div className="formula-box">P(i) = |⟨i|ψ⟩|² = |αᵢ|²</div>
          </div>

          <div className="math-card">
            <h4>4. Reduced Density Matrix & Bloch Vector</h4>
            <p>
              A single qubit projected from a multi-qubit entangled register is described by its partial trace:
            </p>
            <div className="formula-box">ρ = Tr_B(|ψ⟩⟨ψ|), r⃗ = (Tr(ρσ_x), Tr(ρσ_y), Tr(ρσ_z))</div>
          </div>
        </div>
      </section>

      <style>{`
        .about-page-container {
          display: flex;
          flex-direction: column;
          gap: 28px;
          padding: 24px;
          max-width: 1080px;
          margin: 0 auto;
        }

        .about-hero {
          padding: 36px;
          display: flex;
          flex-direction: column;
          align-items: center;
          text-align: center;
          gap: 14px;
        }

        .about-hero-badge {
          display: inline-flex;
          align-items: center;
          gap: 8px;
          padding: 5px 14px;
          border-radius: var(--radius-full);
          background: rgba(0, 242, 254, 0.1);
          border: 1px solid rgba(0, 242, 254, 0.3);
          color: var(--cyan-400);
          font-size: 12.5px;
          font-weight: 600;
        }

        .about-title {
          font-size: 32px;
          font-weight: 800;
        }

        .about-subtitle {
          font-size: 15.5px;
          color: var(--text-secondary);
          max-width: 700px;
          line-height: 1.6;
        }

        .about-section {
          padding: 28px;
          display: flex;
          flex-direction: column;
          gap: 18px;
        }

        .section-title-row {
          display: flex;
          align-items: center;
          gap: 10px;
        }

        .section-title-row h2 {
          font-size: 20px;
          font-weight: 800;
        }

        .section-p {
          font-size: 14px;
          color: var(--text-secondary);
          line-height: 1.6;
        }

        .architecture-grid, .math-cards-grid {
          display: grid;
          grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
          gap: 16px;
        }

        .arch-card, .math-card {
          padding: 18px;
          border-radius: var(--radius-md);
          background: rgba(255, 255, 255, 0.02);
          border: 1px solid var(--border-subtle);
          display: flex;
          flex-direction: column;
          gap: 8px;
        }

        .arch-header {
          display: flex;
          align-items: center;
          gap: 8px;
        }

        .arch-header h4, .math-card h4 {
          font-size: 14px;
          font-weight: 700;
          color: var(--text-primary);
        }

        .arch-card p, .math-card p {
          font-size: 13px;
          color: var(--text-secondary);
          line-height: 1.5;
        }

        .formula-box {
          margin-top: 6px;
          padding: 10px 12px;
          border-radius: var(--radius-sm);
          background: #060914;
          border: 1px solid rgba(0, 242, 254, 0.2);
          font-family: var(--font-mono);
          font-size: 12px;
          font-weight: 600;
          color: var(--cyan-400);
          text-align: center;
        }
      `}</style>
    </div>
  );
};
