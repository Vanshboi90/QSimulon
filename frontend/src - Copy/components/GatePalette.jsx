import React from 'react';
import { SUPPORTED_GATES } from '../utils/circuitSerializer';
import { HelpCircle, Sparkles, Sliders } from 'lucide-react';

export const GatePalette = ({ selectedGate, onSelectGate }) => {
  const categories = ['Single Qubit', 'Two Qubit', 'Three Qubit', 'Parameterized'];

  return (
    <aside className="gate-palette-container glass-card">
      <div className="palette-header">
        <div className="palette-title-row">
          <Sparkles size={16} className="text-cyan-400" />
          <h2 className="palette-title">Gate Palette</h2>
        </div>
        <p className="palette-subtitle">Click a gate to select, then click on circuit wires to place it.</p>
      </div>

      <div className="palette-sections">
        {categories.map((category) => {
          const gates = SUPPORTED_GATES.filter((g) => g.category === category);
          if (gates.length === 0) return null;

          return (
            <div key={category} className="palette-category">
              <div className="category-title">{category}</div>
              <div className="gate-grid">
                {gates.map((gate) => {
                  const isSelected = selectedGate && selectedGate.name === gate.name;
                  return (
                    <div
                      key={gate.name}
                      className={`gate-palette-item ${isSelected ? 'selected' : ''}`}
                      onClick={() => onSelectGate(isSelected ? null : gate)}
                      draggable
                      onDragStart={(e) => {
                        e.dataTransfer.setData('text/plain', JSON.stringify(gate));
                      }}
                      title={`${gate.fullName}: ${gate.description}`}
                    >
                      <div className="gate-box">
                        <span className="gate-symbol">{gate.label}</span>
                        {gate.isParameterized && (
                          <Sliders size={10} className="parameter-indicator" />
                        )}
                      </div>
                      <div className="gate-meta">
                        <span className="gate-name">{gate.fullName}</span>
                        <span className="gate-desc">{gate.description}</span>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          );
        })}
      </div>

      <style>{`
        .gate-palette-container {
          width: var(--palette-width);
          display: flex;
          flex-direction: column;
          padding: 16px;
          height: 100%;
          overflow-y: auto;
          user-select: none;
        }

        .palette-header {
          margin-bottom: 16px;
          padding-bottom: 12px;
          border-bottom: 1px solid var(--border-subtle);
        }

        .palette-title-row {
          display: flex;
          align-items: center;
          gap: 8px;
        }

        .palette-title {
          font-size: 16px;
          font-weight: 700;
          letter-spacing: -0.01em;
        }

        .palette-subtitle {
          font-size: 11.5px;
          color: var(--text-muted);
          margin-top: 4px;
          line-height: 1.4;
        }

        .palette-sections {
          display: flex;
          flex-direction: column;
          gap: 16px;
        }

        .category-title {
          font-size: 11px;
          font-weight: 700;
          text-transform: uppercase;
          letter-spacing: 0.06em;
          color: var(--cyan-400);
          margin-bottom: 8px;
        }

        .gate-grid {
          display: flex;
          flex-direction: column;
          gap: 6px;
        }

        .gate-palette-item {
          display: flex;
          align-items: center;
          gap: 10px;
          padding: 6px 8px;
          border-radius: var(--radius-md);
          background: rgba(255, 255, 255, 0.02);
          border: 1px solid transparent;
          cursor: pointer;
          transition: all var(--transition-fast);
        }

        .gate-palette-item:hover {
          background: rgba(255, 255, 255, 0.06);
          border-color: var(--border-subtle);
          transform: translateX(2px);
        }

        .gate-palette-item.selected {
          background: rgba(0, 242, 254, 0.12);
          border-color: var(--cyan-400);
          box-shadow: 0 0 14px rgba(0, 242, 254, 0.25);
        }

        .gate-box {
          width: 38px;
          height: 38px;
          border-radius: var(--radius-sm);
          background: linear-gradient(135deg, #162044 0%, #0d132a 100%);
          border: 1px solid rgba(0, 242, 254, 0.3);
          display: flex;
          align-items: center;
          justify-content: center;
          position: relative;
          box-shadow: 0 2px 8px rgba(0, 0, 0, 0.4);
          flex-shrink: 0;
        }

        .gate-palette-item.selected .gate-box {
          border-color: var(--cyan-400);
          background: linear-gradient(135deg, rgba(0, 242, 254, 0.25), rgba(147, 51, 234, 0.25));
        }

        .gate-symbol {
          font-family: var(--font-mono);
          font-size: 14px;
          font-weight: 700;
          color: var(--cyan-400);
        }

        .parameter-indicator {
          position: absolute;
          top: 3px;
          right: 3px;
          color: var(--purple-400);
        }

        .gate-meta {
          display: flex;
          flex-direction: column;
          overflow: hidden;
        }

        .gate-name {
          font-size: 12.5px;
          font-weight: 600;
          color: var(--text-primary);
          white-space: nowrap;
          overflow: hidden;
          text-overflow: ellipsis;
        }

        .gate-desc {
          font-size: 10.5px;
          color: var(--text-muted);
          white-space: nowrap;
          overflow: hidden;
          text-overflow: ellipsis;
        }
      `}</style>
    </aside>
  );
};
