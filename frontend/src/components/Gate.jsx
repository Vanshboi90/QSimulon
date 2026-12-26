import React from 'react';
import { formatAngle } from '../utils/circuitSerializer';
import { X, Sliders } from 'lucide-react';

export const Gate = ({ 
  cell, 
  onRemove, 
  onConfigureParameter, 
  isSelected 
}) => {
  if (!cell) return null;

  const isParam = cell.theta !== undefined && cell.theta !== null;
  const angleStr = isParam ? formatAngle(cell.theta) : '';

  const isMeasure = cell.gate_name === 'MEASURE' || cell.gate_name === 'M' || cell.gate_name === 'MEASUREMENT';

  return (
    <div 
      className={`circuit-gate-box ${isSelected ? 'selected' : ''} ${isParam ? 'parameterized' : ''} ${isMeasure ? 'measurement' : ''}`}
      onClick={(e) => {
        if (isParam) {
          e.stopPropagation();
          onConfigureParameter(cell);
        }
      }}
      title={isParam ? `${cell.gate_name} (θ = ${angleStr || 'π/2'}) - Click to edit parameter` : cell.gate_name}
    >
      <div className="gate-symbol-text">
        {cell.gate_name === 'CNOT' || cell.gate_name === 'CX' ? '⊕' : 
         cell.gate_name === 'CZ' ? 'Z' : 
         cell.gate_name === 'SDG' ? 'S†' : 
         cell.gate_name === 'TDG' ? 'T†' : 
         isMeasure ? 'M' : 
         cell.gate_name}
      </div>

      {isParam && (
        <div className="gate-theta-tag">
          {angleStr || 'θ'}
        </div>
      )}

      <button
        className="gate-remove-btn"
        onClick={(e) => {
          e.stopPropagation();
          onRemove();
        }}
        title="Remove gate"
      >
        <X size={10} />
      </button>

      <style>{`
        .circuit-gate-box {
          width: 44px;
          height: 44px;
          border-radius: var(--radius-sm);
          background: linear-gradient(135deg, #1b264f 0%, #0d1532 100%);
          border: 1px solid rgba(0, 242, 254, 0.4);
          box-shadow: 0 4px 12px rgba(0, 0, 0, 0.5), inset 0 1px 1px rgba(255, 255, 255, 0.15);
          display: flex;
          flex-direction: column;
          align-items: center;
          justify-content: center;
          position: relative;
          cursor: pointer;
          transition: all var(--transition-fast);
          z-index: 5;
        }

        .circuit-gate-box:hover {
          border-color: var(--cyan-400);
          box-shadow: 0 0 16px rgba(0, 242, 254, 0.35);
          transform: scale(1.06);
        }

        .circuit-gate-box.selected {
          border-color: var(--cyan-400);
          box-shadow: 0 0 18px rgba(0, 242, 254, 0.5);
        }

        .circuit-gate-box.parameterized {
          border-color: rgba(168, 85, 247, 0.5);
          background: linear-gradient(135deg, #231846 0%, #110d28 100%);
        }

        .circuit-gate-box.measurement {
          border-color: rgba(245, 158, 11, 0.6);
          background: linear-gradient(135deg, #342109 0%, #1a1003 100%);
        }

        .gate-symbol-text {
          font-family: var(--font-mono);
          font-size: 14px;
          font-weight: 700;
          color: var(--cyan-400);
        }

        .circuit-gate-box.parameterized .gate-symbol-text {
          color: var(--purple-400);
        }

        .circuit-gate-box.measurement .gate-symbol-text {
          color: #f59e0b;
        }

        .gate-theta-tag {
          font-family: var(--font-mono);
          font-size: 9px;
          font-weight: 600;
          color: var(--text-secondary);
          margin-top: -2px;
        }

        .gate-remove-btn {
          position: absolute;
          top: -6px;
          right: -6px;
          width: 16px;
          height: 16px;
          border-radius: 50%;
          background: var(--rose-500);
          color: #fff;
          display: none;
          align-items: center;
          justify-content: center;
          box-shadow: 0 2px 6px rgba(0, 0, 0, 0.4);
          z-index: 10;
        }

        .circuit-gate-box:hover .gate-remove-btn {
          display: flex;
        }
      `}</style>
    </div>
  );
};
