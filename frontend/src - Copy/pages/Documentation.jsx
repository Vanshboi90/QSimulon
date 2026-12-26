import React, { useState } from 'react';
import { BookOpen, HelpCircle, Code, Layers, Sliders } from 'lucide-react';
import { SUPPORTED_GATES } from '../utils/circuitSerializer';

export const Documentation = () => {
  const [selectedGateDoc, setSelectedGateDoc] = useState(SUPPORTED_GATES[0]);

  return (
    <div className="docs-page-container">
      <section className="docs-hero glass-card">
        <div className="docs-badge">
          <BookOpen size={16} className="text-cyan-400" />
          <span>Reference Guide</span>
        </div>
        <h1 className="docs-title">Quantum Gate & Operator Documentation</h1>
        <p className="docs-subtitle">
          Comprehensive reference for all standard, multi-qubit, and parameterized quantum logic gates 
          supported by Qsimulon's Python simulator backend.
        </p>
      </section>

      {/* Interactive Gate Explorer */}
      <section className="docs-explorer-section glass-card">
        <div className="explorer-header">
          <h2>Interactive Gate Inspector</h2>
          <p>Select any gate below to inspect its matrix definition, properties, and physical action.</p>
        </div>

        <div className="gate-selector-strip">
          {SUPPORTED_GATES.map((g) => (
            <button
              key={g.name}
              className={`doc-gate-btn ${selectedGateDoc.name === g.name ? 'active' : ''}`}
              onClick={() => setSelectedGateDoc(g)}
            >
              <span className="doc-gate-symbol">{g.label}</span>
              <span className="doc-gate-name">{g.name}</span>
            </button>
          ))}
        </div>

        {selectedGateDoc && (
          <div className="gate-detail-box glass-card">
            <div className="detail-top-row">
              <div className="detail-title-group">
                <span className="detail-symbol-box">{selectedGateDoc.label}</span>
                <div>
                  <h3>{selectedGateDoc.fullName} Gate ({selectedGateDoc.name})</h3>
                  <span className="badge badge-cyan">{selectedGateDoc.category}</span>
                </div>
              </div>

              <div className="qubit-req-badge">
                <span>Acts on {selectedGateDoc.qubits} Qubit{selectedGateDoc.qubits > 1 ? 's' : ''}</span>
              </div>
            </div>

            <p className="detail-desc">{selectedGateDoc.description}</p>

            <div className="matrix-definition-section">
              <h4>Unitary Matrix Definition:</h4>
              <div className="matrix-render-box">
                {selectedGateDoc.name === 'H' && (
                  <pre>{`1/√2 * [ 1   1 ]\n       [ 1  -1 ]`}</pre>
                )}
                {selectedGateDoc.name === 'X' && (
                  <pre>{`[ 0  1 ]\n[ 1  0 ]`}</pre>
                )}
                {selectedGateDoc.name === 'Y' && (
                  <pre>{`[ 0 -i ]\n[ i  0 ]`}</pre>
                )}
                {selectedGateDoc.name === 'Z' && (
                  <pre>{`[ 1  0 ]\n[ 0 -1 ]`}</pre>
                )}
                {selectedGateDoc.name === 'S' && (
                  <pre>{`[ 1  0 ]\n[ 0  i ]`}</pre>
                )}
                {selectedGateDoc.name === 'SDG' && (
                  <pre>{`[ 1   0 ]\n[ 0  -i ]`}</pre>
                )}
                {selectedGateDoc.name === 'T' && (
                  <pre>{`[ 1      0      ]\n[ 0  e^(i*π/4)  ]`}</pre>
                )}
                {selectedGateDoc.name === 'TDG' && (
                  <pre>{`[ 1      0       ]\n[ 0  e^(-i*π/4)  ]`}</pre>
                )}
                {selectedGateDoc.name === 'I' && (
                  <pre>{`[ 1  0 ]\n[ 0  1 ]`}</pre>
                )}
                {selectedGateDoc.name === 'CNOT' && (
                  <pre>{`[ 1  0  0  0 ]\n[ 0  1  0  0 ]\n[ 0  0  0  1 ]\n[ 0  0  1  0 ]`}</pre>
                )}
                {selectedGateDoc.name === 'CZ' && (
                  <pre>{`[ 1  0  0  0 ]\n[ 0  1  0  0 ]\n[ 0  0  1  0 ]\n[ 0  0  0 -1 ]`}</pre>
                )}
                {selectedGateDoc.name === 'SWAP' && (
                  <pre>{`[ 1  0  0  0 ]\n[ 0  0  1  0 ]\n[ 0  1  0  0 ]\n[ 0  0  0  1 ]`}</pre>
                )}
                {selectedGateDoc.name === 'RX' && (
                  <pre>{`[  cos(θ/2)   -i*sin(θ/2) ]\n[ -i*sin(θ/2)   cos(θ/2)  ]`}</pre>
                )}
                {selectedGateDoc.name === 'RY' && (
                  <pre>{`[ cos(θ/2)  -sin(θ/2) ]\n[ sin(θ/2)   cos(θ/2) ]`}</pre>
                )}
                {selectedGateDoc.name === 'RZ' && (
                  <pre>{`[ e^(-i*θ/2)     0      ]\n[     0      e^(i*θ/2)  ]`}</pre>
                )}
                {selectedGateDoc.name === 'PHASE' && (
                  <pre>{`[ 1     0    ]\n[ 0  e^(i*θ) ]`}</pre>
                )}
                {selectedGateDoc.name === 'CCX' && (
                  <pre>{`8x8 Toffoli Permutation Matrix (Flips target qubit when both controls are |1>)`}</pre>
                )}
                {selectedGateDoc.name === 'CSWAP' && (
                  <pre>{`8x8 Fredkin Permutation Matrix (Swaps target qubits when control is |1>)`}</pre>
                )}
              </div>
            </div>
          </div>
        )}
      </section>

      <style>{`
        .docs-page-container {
          display: flex;
          flex-direction: column;
          gap: 28px;
          padding: 24px;
          max-width: 1080px;
          margin: 0 auto;
        }

        .docs-hero {
          padding: 36px;
          display: flex;
          flex-direction: column;
          align-items: center;
          text-align: center;
          gap: 14px;
        }

        .docs-badge {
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

        .docs-title {
          font-size: 30px;
          font-weight: 800;
        }

        .docs-subtitle {
          font-size: 15px;
          color: var(--text-secondary);
          max-width: 720px;
          line-height: 1.6;
        }

        .docs-explorer-section {
          padding: 28px;
          display: flex;
          flex-direction: column;
          gap: 20px;
        }

        .explorer-header h2 {
          font-size: 20px;
          font-weight: 800;
        }

        .explorer-header p {
          font-size: 13.5px;
          color: var(--text-secondary);
          margin-top: 4px;
        }

        .gate-selector-strip {
          display: flex;
          flex-wrap: wrap;
          gap: 8px;
        }

        .doc-gate-btn {
          display: flex;
          align-items: center;
          gap: 8px;
          padding: 8px 14px;
          border-radius: var(--radius-md);
          background: rgba(255, 255, 255, 0.03);
          border: 1px solid var(--border-subtle);
          color: var(--text-secondary);
          transition: all var(--transition-fast);
        }

        .doc-gate-btn:hover {
          background: rgba(255, 255, 255, 0.08);
          color: var(--text-primary);
        }

        .doc-gate-btn.active {
          background: rgba(0, 242, 254, 0.15);
          border-color: var(--cyan-400);
          color: var(--cyan-400);
        }

        .doc-gate-symbol {
          font-family: var(--font-mono);
          font-weight: 800;
        }

        .doc-gate-name {
          font-size: 12px;
        }

        .gate-detail-box {
          padding: 24px;
          display: flex;
          flex-direction: column;
          gap: 16px;
          background: rgba(8, 12, 28, 0.7);
        }

        .detail-top-row {
          display: flex;
          align-items: center;
          justify-content: space-between;
          border-bottom: 1px solid var(--border-subtle);
          padding-bottom: 14px;
        }

        .detail-title-group {
          display: flex;
          align-items: center;
          gap: 16px;
        }

        .detail-symbol-box {
          width: 50px;
          height: 50px;
          border-radius: var(--radius-md);
          background: linear-gradient(135deg, #162044 0%, #0d132a 100%);
          border: 1px solid var(--cyan-400);
          box-shadow: 0 0 16px rgba(0, 242, 254, 0.3);
          display: flex;
          align-items: center;
          justify-content: center;
          font-family: var(--font-mono);
          font-size: 20px;
          font-weight: 800;
          color: var(--cyan-400);
        }

        .detail-title-group h3 {
          font-size: 18px;
          font-weight: 800;
          margin-bottom: 4px;
        }

        .qubit-req-badge {
          font-size: 12px;
          font-weight: 600;
          color: var(--text-muted);
          background: rgba(255, 255, 255, 0.04);
          padding: 6px 12px;
          border-radius: var(--radius-full);
          border: 1px solid var(--border-subtle);
        }

        .detail-desc {
          font-size: 14px;
          color: var(--text-secondary);
          line-height: 1.6;
        }

        .matrix-definition-section h4 {
          font-size: 13px;
          font-weight: 700;
          color: var(--text-muted);
          margin-bottom: 8px;
        }

        .matrix-render-box {
          background: #050812;
          padding: 16px;
          border-radius: var(--radius-md);
          border: 1px solid rgba(0, 242, 254, 0.2);
          font-family: var(--font-mono);
          font-size: 13px;
          color: var(--cyan-400);
          overflow-x: auto;
        }
      `}</style>
    </div>
  );
};
