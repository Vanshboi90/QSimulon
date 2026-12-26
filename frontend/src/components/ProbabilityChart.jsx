import React from 'react';
import { BarChart3 } from 'lucide-react';

export const ProbabilityChart = ({ probabilities, numQubits = 2 }) => {
  if (!probabilities || Object.keys(probabilities).length === 0) {
    return (
      <div className="prob-chart-empty glass-card">
        <BarChart3 size={32} className="text-muted" />
        <p>No probability distribution data available.</p>
      </div>
    );
  }

  // Sorted entries by binary state order
  const entries = Object.entries(probabilities).sort(([a], [b]) => a.localeCompare(b));
  const maxProb = Math.max(...entries.map(([, p]) => p), 0.001);

  return (
    <div className="probability-chart-card glass-card">
      <div className="chart-header">
        <div className="title-row">
          <BarChart3 size={16} className="text-cyan-400" />
          <h3 className="card-title">Theoretical Probability Distribution (|α|²)</h3>
        </div>
        <span className="badge badge-cyan">{entries.length} Basis States</span>
      </div>

      <div className="chart-bars-container">
        {entries.map(([bitstring, prob]) => {
          const pct = (prob * 100).toFixed(2);
          const heightPct = Math.max((prob / maxProb) * 100, 2);
          const isNonZero = prob > 1e-4;

          return (
            <div key={bitstring} className="bar-column" title={`|${bitstring}⟩: ${pct}% (prob = ${prob.toFixed(6)})`}>
              <div className="bar-value-label">{isNonZero ? `${pct}%` : ''}</div>
              <div className="bar-track">
                <div 
                  className={`bar-fill ${isNonZero ? 'active-fill' : 'zero-fill'}`}
                  style={{ height: `${heightPct}%` }}
                />
              </div>
              <div className="bar-x-label">|{bitstring}⟩</div>
            </div>
          );
        })}
      </div>

      <style>{`
        .probability-chart-card {
          padding: 16px;
          display: flex;
          flex-direction: column;
          gap: 16px;
        }

        .chart-header {
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding-bottom: 10px;
          border-bottom: 1px solid var(--border-subtle);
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

        .chart-bars-container {
          display: flex;
          align-items: flex-end;
          justify-content: space-around;
          gap: 12px;
          height: 180px;
          padding: 10px 0 6px 0;
          overflow-x: auto;
        }

        .bar-column {
          flex: 1;
          min-width: 48px;
          max-width: 80px;
          display: flex;
          flex-direction: column;
          align-items: center;
          height: 100%;
          cursor: pointer;
        }

        .bar-value-label {
          font-family: var(--font-mono);
          font-size: 11px;
          font-weight: 700;
          color: var(--cyan-400);
          height: 16px;
          margin-bottom: 4px;
        }

        .bar-track {
          flex: 1;
          width: 100%;
          background: var(--bg-tertiary);
          border-radius: var(--radius-sm) var(--radius-sm) 0 0;
          display: flex;
          align-items: flex-end;
          position: relative;
          border: 1px solid var(--border-subtle);
          border-bottom: 2px solid var(--cyan-400);
        }

        .bar-fill {
          width: 100%;
          border-radius: var(--radius-sm) var(--radius-sm) 0 0;
          transition: height 0.4s cubic-bezier(0.16, 1, 0.3, 1);
        }

        .active-fill {
          background: linear-gradient(180deg, #0284c7 0%, #2563eb 100%);
        }

        .zero-fill {
          background: var(--border-subtle);
          height: 2px !important;
        }

        .bar-column:hover .active-fill {
          background: linear-gradient(180deg, #0369a1 0%, #1d4ed8 100%);
        }

        .bar-x-label {
          font-family: var(--font-mono);
          font-size: 12px;
          font-weight: 600;
          color: var(--text-secondary);
          margin-top: 8px;
        }

        .prob-chart-empty {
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
