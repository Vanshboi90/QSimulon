import React from 'react';
import { SUPPORTED_GATES } from '../utils/circuitSerializer';
import { Sparkles, Sliders, ChevronsLeft, ChevronsRight } from 'lucide-react';
import { useResizablePanel } from '../hooks/useResizablePanel';

export const GatePalette = ({ selectedGate, onSelectGate }) => {
  const categories = ['Single Qubit', 'Two Qubit', 'Three Qubit', 'Parameterized', 'Measurement'];

  const {
    width,
    isCollapsed,
    toggleCollapse,
    isResizing,
    handlePointerDown,
    handleKeyDown,
    minWidth,
    maxWidth,
  } = useResizablePanel({
    storageKeyPrefix: 'qsimulon.gatePalette',
    defaultWidth: 260,
    minWidth: 220,
    maxWidth: 480,
    defaultCollapsed: false,
  });

  const currentWidth = isCollapsed ? 56 : width;

  return (
    <aside
      className={`gate-palette-wrapper ${isCollapsed ? 'collapsed' : ''} ${isResizing ? 'resizing' : ''}`}
      style={{ width: `${currentWidth}px` }}
    >
      <div className="gate-palette-container glass-card">
        {/* Header */}
        <div className="palette-header">
          {!isCollapsed ? (
            <div className="palette-header-content">
              <div className="palette-title-row">
                <Sparkles size={16} className="text-cyan-400" />
                <h2 className="palette-title">Gate Palette</h2>
              </div>
              <p className="palette-subtitle">Click a gate to select, then click on circuit wires to place it.</p>
            </div>
          ) : (
            <div className="palette-header-collapsed">
              <Sparkles size={16} className="text-cyan-400" title="Gate Palette" />
            </div>
          )}

          <button
            className="collapse-toggle-btn"
            onClick={toggleCollapse}
            aria-label={isCollapsed ? 'Expand gate palette' : 'Collapse gate palette'}
            title={isCollapsed ? 'Expand gate palette' : 'Collapse gate palette'}
          >
            {isCollapsed ? <ChevronsRight size={16} /> : <ChevronsLeft size={16} />}
          </button>
        </div>

        {/* Sections / Content */}
        {!isCollapsed ? (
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
        ) : (
          /* Minimized Stacked Gate Icons Rail */
          <div className="palette-collapsed-rail">
            {SUPPORTED_GATES.map((gate) => {
              const isSelected = selectedGate && selectedGate.name === gate.name;
              return (
                <div
                  key={gate.name}
                  className={`gate-box collapsed-gate-box ${isSelected ? 'selected' : ''}`}
                  onClick={() => onSelectGate(isSelected ? null : gate)}
                  draggable
                  onDragStart={(e) => {
                    e.dataTransfer.setData('text/plain', JSON.stringify(gate));
                  }}
                  title={`${gate.label} - ${gate.fullName}: ${gate.description}`}
                >
                  <span className="gate-symbol">{gate.label}</span>
                  {gate.isParameterized && (
                    <Sliders size={9} className="parameter-indicator" />
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Drag Handle Resizer */}
      {!isCollapsed && (
        <div
          className="gate-palette-resizer"
          onPointerDown={handlePointerDown}
          onKeyDown={handleKeyDown}
          role="separator"
          aria-orientation="vertical"
          aria-label="Resize gate palette"
          aria-valuenow={Math.round(width)}
          aria-valuemin={minWidth}
          aria-valuemax={maxWidth}
          tabIndex={0}
        />
      )}

      <style>{`
        .gate-palette-wrapper {
          position: sticky;
          top: calc(var(--header-height) + 16px);
          max-height: calc(100vh - 100px);
          flex-shrink: 0;
          transition: width 0.2s cubic-bezier(0.16, 1, 0.3, 1);
          overflow: hidden;
        }

        .gate-palette-wrapper.resizing {
          transition: none !important;
        }

        .gate-palette-container {
          width: 100%;
          max-height: calc(100vh - 100px);
          display: flex;
          flex-direction: column;
          padding: 16px;
          overflow-y: auto;
          overflow-x: auto;
          user-select: none;
          box-sizing: border-box;
        }

        .gate-palette-container::-webkit-scrollbar {
          width: 6px;
          height: 6px;
        }

        .gate-palette-container::-webkit-scrollbar-track {
          background: rgba(15, 23, 42, 0.6);
          border-radius: 3px;
        }

        .gate-palette-container::-webkit-scrollbar-thumb {
          background: rgba(0, 242, 254, 0.35);
          border-radius: 3px;
        }

        .gate-palette-container::-webkit-scrollbar-thumb:hover {
          background: var(--cyan-400);
        }

        .gate-palette-wrapper.collapsed .gate-palette-container {
          padding: 12px 8px;
          align-items: center;
        }

        .palette-header {
          display: flex;
          align-items: flex-start;
          justify-content: space-between;
          margin-bottom: 16px;
          padding-bottom: 12px;
          border-bottom: 1px solid var(--border-subtle);
          width: 100%;
        }

        .gate-palette-wrapper.collapsed .palette-header {
          flex-direction: column;
          align-items: center;
          gap: 8px;
          margin-bottom: 12px;
          padding-bottom: 8px;
        }

        .palette-header-content {
          display: flex;
          flex-direction: column;
          flex: 1;
        }

        .palette-header-collapsed {
          display: flex;
          align-items: center;
          justify-content: center;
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

        .collapse-toggle-btn {
          display: inline-flex;
          align-items: center;
          justify-content: center;
          width: 28px;
          height: 28px;
          border-radius: var(--radius-sm);
          background: rgba(255, 255, 255, 0.05);
          border: 1px solid var(--border-subtle);
          color: var(--text-secondary);
          transition: all var(--transition-fast);
          cursor: pointer;
          flex-shrink: 0;
        }

        .collapse-toggle-btn:hover {
          background: rgba(0, 242, 254, 0.15);
          color: var(--cyan-400);
          border-color: var(--cyan-400);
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
          cursor: pointer;
          transition: all var(--transition-fast);
        }

        .gate-palette-item.selected .gate-box,
        .collapsed-gate-box.selected {
          border-color: var(--cyan-400);
          background: linear-gradient(135deg, rgba(0, 242, 254, 0.25), rgba(147, 51, 234, 0.25));
          box-shadow: 0 0 12px rgba(0, 242, 254, 0.4);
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

        /* Collapsed Rail Styles */
        .palette-collapsed-rail {
          display: flex;
          flex-direction: column;
          align-items: center;
          gap: 8px;
          width: 100%;
          overflow-y: auto;
        }

        .collapsed-gate-box {
          width: 36px;
          height: 36px;
        }

        .collapsed-gate-box:hover {
          transform: scale(1.08);
          border-color: var(--cyan-400);
        }

        /* Drag Resizer Handle */
        .gate-palette-resizer {
          position: absolute;
          right: -5px;
          top: 0;
          bottom: 0;
          width: 8px;
          cursor: col-resize;
          z-index: 30;
          touch-action: none;
          display: flex;
          align-items: center;
          justify-content: center;
        }

        .gate-palette-resizer::after {
          content: '';
          width: 3px;
          height: 36px;
          border-radius: 3px;
          background: rgba(148, 163, 184, 0.25);
          transition: all var(--transition-fast);
        }

        .gate-palette-resizer:hover::after,
        .gate-palette-wrapper.resizing .gate-palette-resizer::after {
          background: var(--cyan-400);
          height: 54px;
          box-shadow: 0 0 10px rgba(0, 242, 254, 0.8);
        }

        .gate-palette-resizer:focus-visible {
          outline: none;
        }

        .gate-palette-resizer:focus-visible::after {
          background: var(--cyan-400);
          box-shadow: 0 0 0 2px rgba(0, 242, 254, 0.5);
        }
      `}</style>
    </aside>
  );
};

