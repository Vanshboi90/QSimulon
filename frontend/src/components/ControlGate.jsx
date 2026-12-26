import React from 'react';
import { X } from 'lucide-react';

export const ControlGate = ({ cell, onRemove }) => {
  if (!cell) return null;

  const isControlPoint = cell.type === 'control_point';
  const isSwap = cell.gate_name === 'SWAP' || cell.type === 'swap_node';
  const isTarget = cell.type === 'target_gate';

  return (
    <div className="control-gate-node-wrapper" title={`${cell.gate_name} node`}>
      {isControlPoint ? (
        <div className="control-dot" />
      ) : isSwap ? (
        <div className="swap-cross">✕</div>
      ) : (
        <div className="target-target-box">
          <span className="target-symbol">
            {cell.gate_name === 'CZ' ? 'Z' : '⊕'}
          </span>
        </div>
      )}

      <button
        className="node-remove-btn"
        onClick={(e) => {
          e.stopPropagation();
          onRemove();
        }}
        title="Remove gate"
      >
        <X size={10} />
      </button>

      <style>{`
        .control-gate-node-wrapper {
          width: 44px;
          height: 44px;
          display: flex;
          align-items: center;
          justify-content: center;
          position: relative;
          z-index: 5;
          cursor: pointer;
        }

        .control-dot {
          width: 16px;
          height: 16px;
          border-radius: 50%;
          background: var(--cyan-400);
          box-shadow: 0 0 12px rgba(0, 242, 254, 0.7);
          transition: transform var(--transition-fast);
        }

        .control-gate-node-wrapper:hover .control-dot {
          transform: scale(1.25);
        }

        .swap-cross {
          font-family: var(--font-mono);
          font-size: 20px;
          font-weight: 800;
          color: var(--cyan-400);
          text-shadow: 0 0 10px rgba(0, 242, 254, 0.6);
        }

        .target-target-box {
          width: 40px;
          height: 40px;
          border-radius: var(--radius-sm);
          background: linear-gradient(135deg, #1b264f 0%, #0d1532 100%);
          border: 1px solid var(--cyan-400);
          box-shadow: 0 0 14px rgba(0, 242, 254, 0.4);
          display: flex;
          align-items: center;
          justify-content: center;
        }

        .target-symbol {
          font-family: var(--font-mono);
          font-size: 18px;
          font-weight: 700;
          color: var(--cyan-400);
        }

        .node-remove-btn {
          position: absolute;
          top: -4px;
          right: -4px;
          width: 16px;
          height: 16px;
          border-radius: 50%;
          background: var(--rose-500);
          color: #fff;
          display: none;
          align-items: center;
          justify-content: center;
          z-index: 10;
        }

        .control-gate-node-wrapper:hover .node-remove-btn {
          display: flex;
        }
      `}</style>
    </div>
  );
};
