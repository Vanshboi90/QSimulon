import React, { useState, useEffect } from 'react';
import { parseAngleExpression, formatAngle } from '../utils/circuitSerializer';
import { Sliders, X, Check } from 'lucide-react';

export const ParameterModal = ({ isOpen, gateData, onApply, onCancel }) => {
  const [angleInput, setAngleInput] = useState('π/2');
  const [parsedValue, setParsedValue] = useState(Math.PI / 2);

  useEffect(() => {
    if (gateData && gateData.theta !== undefined && gateData.theta !== null) {
      setAngleInput(formatAngle(gateData.theta));
      setParsedValue(gateData.theta);
    } else {
      setAngleInput('π/2');
      setParsedValue(Math.PI / 2);
    }
  }, [gateData, isOpen]);

  const handleInputChange = (e) => {
    const val = e.target.value;
    setAngleInput(val);
    setParsedValue(parseAngleExpression(val));
  };

  const setPreset = (expr) => {
    setAngleInput(expr);
    setParsedValue(parseAngleExpression(expr));
  };

  const handleApply = () => {
    onApply(parsedValue);
  };

  if (!isOpen || !gateData) return null;

  const presets = [
    { label: '0', expr: '0' },
    { label: 'π/4', expr: 'π/4' },
    { label: 'π/2', expr: 'π/2' },
    { label: '3π/4', expr: '3π/4' },
    { label: 'π', expr: 'π' },
    { label: '3π/2', expr: '3π/2' },
    { label: '2π', expr: '2π' },
    { label: '-π/2', expr: '-π/2' },
  ];

  return (
    <div className="modal-backdrop animate-fade-in" onClick={onCancel}>
      <div className="parameter-modal-card glass-card-glow" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div className="modal-title-row">
            <Sliders size={18} className="text-cyan-400" />
            <h3 className="modal-title">Configure Parameter: {gateData.name || gateData.gate_name}</h3>
          </div>
          <button className="modal-close-btn" onClick={onCancel}>
            <X size={16} />
          </button>
        </div>

        <div className="modal-body">
          <p className="modal-description">
            Specify rotation / phase angle θ for gate on Qubit {gateData.target ?? gateData.qIndex ?? 0}.
          </p>

          <div className="input-group">
            <label className="input-label">Angle Expression (θ):</label>
            <div className="angle-input-wrapper">
              <input
                type="text"
                className="angle-text-input"
                value={angleInput}
                onChange={handleInputChange}
                placeholder="e.g. π/2, 3.1415, pi/4"
                autoFocus
                onKeyDown={(e) => {
                  if (e.key === 'Enter') handleApply();
                }}
              />
              <div className="parsed-value-badge" title="Evaluated angle in radians">
                {parsedValue.toFixed(4)} rad
              </div>
            </div>
          </div>

          <div className="presets-section">
            <span className="presets-label">Common Angle Presets:</span>
            <div className="presets-grid">
              {presets.map((p) => (
                <button
                  key={p.label}
                  type="button"
                  className={`preset-pill ${angleInput === p.expr ? 'active' : ''}`}
                  onClick={() => setPreset(p.expr)}
                >
                  {p.label}
                </button>
              ))}
            </div>
          </div>
        </div>

        <div className="modal-footer">
          <button type="button" className="btn-secondary" onClick={onCancel}>
            Cancel
          </button>
          <button type="button" className="btn-primary" onClick={handleApply}>
            <Check size={16} />
            Apply Angle
          </button>
        </div>
      </div>

      <style>{`
        .modal-backdrop {
          position: fixed;
          inset: 0;
          background: rgba(4, 7, 18, 0.75);
          backdrop-filter: blur(8px);
          display: flex;
          align-items: center;
          justify-content: center;
          z-index: 2000;
          padding: 20px;
        }

        .parameter-modal-card {
          width: 100%;
          max-width: 440px;
          background: var(--bg-modal);
          border: 1px solid var(--border-accent);
          border-radius: var(--radius-lg);
          overflow: hidden;
        }

        .modal-header {
          padding: 16px 20px;
          display: flex;
          align-items: center;
          justify-content: space-between;
          border-bottom: 1px solid var(--border-subtle);
        }

        .modal-title-row {
          display: flex;
          align-items: center;
          gap: 10px;
        }

        .modal-title {
          font-size: 16px;
          font-weight: 700;
        }

        .modal-close-btn {
          color: var(--text-muted);
          padding: 4px;
          border-radius: 4px;
          transition: color var(--transition-fast);
        }

        .modal-close-btn:hover {
          color: var(--text-primary);
        }

        .modal-body {
          padding: 20px;
          display: flex;
          flex-direction: column;
          gap: 16px;
        }

        .modal-description {
          font-size: 13px;
          color: var(--text-secondary);
        }

        .input-group {
          display: flex;
          flex-direction: column;
          gap: 6px;
        }

        .input-label {
          font-size: 12px;
          font-weight: 600;
          color: var(--text-muted);
        }

        .angle-input-wrapper {
          display: flex;
          align-items: center;
          gap: 8px;
        }

        .angle-text-input {
          flex: 1;
          font-family: var(--font-mono);
          font-size: 15px;
          font-weight: 600;
          padding: 10px 14px;
        }

        .parsed-value-badge {
          padding: 8px 12px;
          background: rgba(0, 242, 254, 0.1);
          border: 1px solid rgba(0, 242, 254, 0.25);
          color: var(--cyan-400);
          border-radius: var(--radius-sm);
          font-family: var(--font-mono);
          font-size: 12px;
          font-weight: 600;
          white-space: nowrap;
        }

        .presets-section {
          display: flex;
          flex-direction: column;
          gap: 8px;
        }

        .presets-label {
          font-size: 12px;
          font-weight: 600;
          color: var(--text-muted);
        }

        .presets-grid {
          display: flex;
          flex-wrap: wrap;
          gap: 6px;
        }

        .preset-pill {
          padding: 5px 10px;
          border-radius: var(--radius-sm);
          background: rgba(255, 255, 255, 0.04);
          border: 1px solid var(--border-subtle);
          color: var(--text-secondary);
          font-family: var(--font-mono);
          font-size: 12px;
          font-weight: 600;
          transition: all var(--transition-fast);
        }

        .preset-pill:hover {
          background: rgba(255, 255, 255, 0.1);
          color: var(--text-primary);
          border-color: var(--border-medium);
        }

        .preset-pill.active {
          background: rgba(0, 242, 254, 0.15);
          color: var(--cyan-400);
          border-color: var(--cyan-400);
        }

        .modal-footer {
          padding: 14px 20px;
          display: flex;
          align-items: center;
          justify-content: flex-end;
          gap: 10px;
          border-top: 1px solid var(--border-subtle);
          background: rgba(0, 0, 0, 0.2);
        }
      `}</style>
    </div>
  );
};
