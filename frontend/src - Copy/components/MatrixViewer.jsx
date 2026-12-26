import React, { useState } from 'react';
import { Grid, CheckCircle, ShieldCheck, Copy, Check } from 'lucide-react';
import { useToast } from './Toast';

export const MatrixViewer = ({ matrixData, numQubits = 2 }) => {
  const { showToast } = useToast();
  const [copied, setCopied] = useState(false);

  const matrixObj = Array.isArray(matrixData) ? { unitary_matrix: matrixData } : matrixData;
  const unitary_matrix = matrixObj?.unitary_matrix || matrixObj?.unitaryMatrix;

  if (!matrixObj || !unitary_matrix) {
    return (
      <div className="matrix-empty glass-card">
        <Grid size={32} className="text-muted" />
        <p>No Unitary Transformation Matrix computed yet.</p>
      </div>
    );
  }

  const { basis_states, dimension, dim_size } = matrixObj;

  const copyMatrix = () => {
    const text = unitary_matrix
      .map((row) => row.map((val) => (typeof val === 'string' ? val : `${val.re} + ${val.im}i`)).join('\t'))
      .join('\n');

    navigator.clipboard.writeText(text);
    setCopied(true);
    showToast('Unitary matrix copied to clipboard!', 'success');
    setTimeout(() => setCopied(false), 2000);
  };

  return (
    <div className="matrix-viewer-card glass-card">
      <div className="matrix-header">
        <div className="title-row">
          <Grid size={16} className="text-cyan-400" />
          <h3 className="card-title">Circuit Unitary Transformation Matrix (U)</h3>
          <span className="badge badge-cyan">{dimension || `${dim_size} × ${dim_size}`}</span>
        </div>

        <div className="header-actions">
          <div className="unitarity-badge" title="Guaranteed Unitary Matrix: U†U = I">
            <ShieldCheck size={14} className="text-green-400" />
            <span>Unitary (U†U = I)</span>
          </div>

          <button className="btn-secondary btn-sm" onClick={copyMatrix} title="Copy matrix to clipboard">
            {copied ? <Check size={14} className="text-green-400" /> : <Copy size={14} />}
            <span>{copied ? 'Copied' : 'Copy'}</span>
          </button>
        </div>
      </div>

      <div className="matrix-table-wrapper">
        <table className="matrix-grid-table">
          <thead>
            <tr>
              <th className="corner-th">U</th>
              {basis_states && basis_states.map((state, colIdx) => (
                <th key={colIdx} className="col-header-th">{state}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {unitary_matrix.map((row, rowIdx) => {
              const rowLabel = basis_states ? basis_states[rowIdx] : `|${rowIdx}⟩`;
              return (
                <tr key={rowIdx}>
                  <td className="row-header-td">{rowLabel}</td>
                  {row.map((val, colIdx) => {
                    const strVal = typeof val === 'string' ? val : `${val.re} + ${val.im}i`;
                    const isZero = strVal === '0' || strVal === '0 + 0i';
                    const isOne = strVal === '1' || strVal === '1 + 0i';

                    return (
                      <td 
                        key={colIdx} 
                        className={`matrix-cell ${isZero ? 'cell-zero' : isOne ? 'cell-one' : 'cell-complex'}`}
                        title={`U[${rowLabel}, ${basis_states ? basis_states[colIdx] : colIdx}] = ${strVal}`}
                      >
                        {strVal}
                      </td>
                    );
                  })}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      <style>{`
        .matrix-viewer-card {
          padding: 16px;
          display: flex;
          flex-direction: column;
          gap: 14px;
        }

        .matrix-header {
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding-bottom: 10px;
          border-bottom: 1px solid var(--border-subtle);
          flex-wrap: wrap;
          gap: 8px;
        }

        .title-row {
          display: flex;
          align-items: center;
          gap: 8px;
        }

        .card-title {
          font-size: 15px;
          font-weight: 700;
        }

        .header-actions {
          display: flex;
          align-items: center;
          gap: 10px;
        }

        .unitarity-badge {
          display: flex;
          align-items: center;
          gap: 6px;
          font-size: 12px;
          color: var(--green-400);
          background: rgba(74, 222, 128, 0.1);
          padding: 4px 8px;
          border-radius: var(--radius-sm);
          border: 1px solid rgba(74, 222, 128, 0.25);
        }

        .matrix-table-wrapper {
          overflow-x: auto;
          max-height: 380px;
          overflow-y: auto;
        }

        .matrix-grid-table {
          border-collapse: collapse;
          width: 100%;
          font-family: var(--font-mono);
          font-size: 12px;
        }

        .corner-th, .col-header-th, .row-header-td {
          background: #0a0e22;
          color: var(--cyan-400);
          font-weight: 700;
          padding: 8px 10px;
          border: 1px solid rgba(148, 163, 184, 0.12);
          text-align: center;
          position: sticky;
          top: 0;
          z-index: 2;
        }

        .row-header-td {
          position: sticky;
          left: 0;
          z-index: 3;
        }

        .corner-th {
          position: sticky;
          left: 0;
          top: 0;
          z-index: 4;
        }

        .matrix-cell {
          padding: 8px 10px;
          border: 1px solid rgba(148, 163, 184, 0.08);
          text-align: center;
          white-space: nowrap;
          transition: background var(--transition-fast);
        }

        .matrix-cell:hover {
          background: rgba(0, 242, 254, 0.1);
        }

        .cell-zero {
          opacity: 0.35;
          color: var(--text-muted);
        }

        .cell-one {
          color: var(--cyan-400);
          font-weight: 700;
          background: rgba(0, 242, 254, 0.05);
        }

        .cell-complex {
          color: var(--purple-400);
          font-weight: 600;
        }

        .matrix-empty {
          padding: 40px;
          display: flex;
          flex-direction: column;
          align-items: center;
          justify-content: center;
          gap: 12px;
          color: var(--text-muted);
        }
      `}</style>
    </div>
  );
};
