import React from 'react';
import { Target, Hash, Percent } from 'lucide-react';

export const MeasurementHistogram = ({ counts, shots = 1000 }) => {
  if (!counts || Object.keys(counts).length === 0) {
    return (
      <div className="histogram-empty glass-card">
        <Target size={32} className="text-muted" />
        <p>No measurement shots data. Specify shots and run simulation.</p>
      </div>
    );
  }

  const entries = Object.entries(counts).sort(([a], [b]) => a.localeCompare(b));
  const totalCounts = Object.values(counts).reduce((a, b) => a + b, 0);
  const maxCount = Math.max(...Object.values(counts), 1);

  return (
    <div className="measurement-histogram-card glass-card">
      <div className="histogram-header">
        <div className="title-row">
          <Target size={16} className="text-purple-400" />
          <h3 className="card-title">Measurement Sample Histogram (Counts)</h3>
        </div>
        <div className="histogram-meta">
          <span className="badge badge-purple">{totalCounts.toLocaleString()} Total Shots</span>
          <span className="badge badge-cyan">{entries.length} Outcomes</span>
        </div>
      </div>

      <div className="histogram-bars-container">
        {entries.map(([bitstring, count]) => {
          const pct = ((count / totalCounts) * 100).toFixed(2);
          const heightPct = Math.max((count / maxCount) * 100, 4);

          return (
            <div key={bitstring} className="hist-bar-column" title={`|${bitstring}⟩: ${count} counts (${pct}%)`}>
              <div className="hist-count-label">{count}</div>
              <div className="hist-track">
                <div 
                  className="hist-fill" 
                  style={{ height: `${heightPct}%` }}
                />
              </div>
              <div className="hist-x-label">
                <span className="bit-text">|{bitstring}⟩</span>
                <span className="pct-text">{pct}%</span>
              </div>
            </div>
          );
        })}
      </div>

      <style>{`
        .measurement-histogram-card {
          padding: 16px;
          display: flex;
          flex-direction: column;
          gap: 16px;
        }

        .histogram-header {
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

        .histogram-meta {
          display: flex;
          align-items: center;
          gap: 8px;
        }

        .histogram-bars-container {
          display: flex;
          align-items: flex-end;
          justify-content: space-around;
          gap: 12px;
          height: 190px;
          padding: 10px 0 6px 0;
          overflow-x: auto;
        }

        .hist-bar-column {
          flex: 1;
          min-width: 54px;
          max-width: 90px;
          display: flex;
          flex-direction: column;
          align-items: center;
          height: 100%;
          cursor: pointer;
        }

        .hist-count-label {
          font-family: var(--font-mono);
          font-size: 11.5px;
          font-weight: 700;
          color: var(--purple-400);
          height: 16px;
          margin-bottom: 4px;
        }

        .hist-track {
          flex: 1;
          width: 100%;
          background: rgba(255, 255, 255, 0.03);
          border-radius: var(--radius-sm) var(--radius-sm) 0 0;
          display: flex;
          align-items: flex-end;
          position: relative;
          border: 1px solid rgba(148, 163, 184, 0.08);
          border-bottom: 2px solid var(--purple-500);
        }

        .hist-fill {
          width: 100%;
          border-radius: var(--radius-sm) var(--radius-sm) 0 0;
          background: linear-gradient(180deg, #a855f7 0%, #7e22ce 50%, #2563eb 100%);
          box-shadow: 0 0 16px rgba(168, 85, 247, 0.45);
          transition: height 0.4s cubic-bezier(0.16, 1, 0.3, 1);
        }

        .hist-bar-column:hover .hist-fill {
          background: linear-gradient(180deg, #c084fc 0%, #a855f7 100%);
          box-shadow: 0 0 22px rgba(168, 85, 247, 0.7);
        }

        .hist-x-label {
          display: flex;
          flex-direction: column;
          align-items: center;
          margin-top: 8px;
          font-family: var(--font-mono);
        }

        .bit-text {
          font-size: 12px;
          font-weight: 700;
          color: var(--text-primary);
        }

        .pct-text {
          font-size: 10.5px;
          color: var(--text-muted);
        }

        .histogram-empty {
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
