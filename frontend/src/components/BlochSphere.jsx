import React, { useState, useEffect, useRef } from 'react';
import { Compass, Rotate3d, Info } from 'lucide-react';

export const BlochSphere = ({ blochData, numQubits = 2 }) => {
  const [activeQubit, setActiveQubit] = useState(0);
  const canvasRef = useRef(null);

  // Rotation angles for 3D projection
  const [rotX, setRotX] = useState(0.35);
  const [rotY, setRotY] = useState(-0.45);
  const isDraggingRef = useRef(false);
  const lastMousePosRef = useRef({ x: 0, y: 0 });

  // Get active qubit's (x, y, z) vector
  const currentVector = (blochData && blochData[activeQubit]) || { x: 0, y: 0, z: 1 };
  const { x = 0, y = 0, z = 0 } = currentVector;

  const vectorLength = currentVector.length !== undefined ? currentVector.length : currentVector.blochVectorLength !== undefined ? currentVector.blochVectorLength : Math.sqrt(x * x + y * y + z * z);
  const reducedPurity = currentVector.reduced_purity !== undefined ? currentVector.reduced_purity : (1 + vectorLength * vectorLength) / 2;

  const isUndefined = vectorLength < 1e-10 || currentVector.has_valid_direction === false;
  const rawTheta = currentVector.theta !== undefined ? currentVector.theta : (isUndefined ? null : Math.acos(Math.max(-1, Math.min(1, z / (vectorLength || 1)))));
  const rawPhi = currentVector.phi !== undefined ? currentVector.phi : (isUndefined ? null : Math.atan2(y, x));

  // 3D Canvas rendering
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let animId;
    const width = canvas.width;
    const height = canvas.height;
    const cx = width / 2;
    const cy = height / 2;
    const radius = Math.min(width, height) * 0.38;

    // 3D Rotation helper
    const project = (px, py, pz) => {
      // Rotate around X axis
      const cosX = Math.cos(rotX);
      const sinX = Math.sin(rotX);
      const y1 = py * cosX - pz * sinX;
      const z1 = py * sinX + pz * cosX;

      // Rotate around Y axis
      const cosY = Math.cos(rotY);
      const sinY = Math.sin(rotY);
      const x2 = px * cosY + z1 * sinY;
      const z2 = -px * sinY + z1 * cosY;

      return {
        x: cx + x2 * radius,
        y: cy - y1 * radius,
        depth: z2,
      };
    };

    const render = () => {
      ctx.clearRect(0, 0, width, height);

      // Draw background sphere aura
      const grad = ctx.createRadialGradient(cx, cy, radius * 0.2, cx, cy, radius * 1.1);
      grad.addColorStop(0, 'rgba(0, 242, 254, 0.04)');
      grad.addColorStop(0.8, 'rgba(147, 51, 234, 0.03)');
      grad.addColorStop(1, 'transparent');
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(cx, cy, radius, 0, Math.PI * 2);
      ctx.fill();

      // Outer boundary ring
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.4)';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(cx, cy, radius, 0, Math.PI * 2);
      ctx.stroke();

      // Equator circle (XY plane)
      ctx.strokeStyle = 'rgba(0, 242, 254, 0.38)';
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      for (let angle = 0; angle <= Math.PI * 2; angle += 0.05) {
        const p = project(Math.cos(angle), Math.sin(angle), 0);
        if (angle === 0) ctx.moveTo(p.x, p.y);
        else ctx.lineTo(p.x, p.y);
      }
      ctx.stroke();

      // Meridian circle (XZ plane)
      ctx.strokeStyle = 'rgba(168, 85, 247, 0.32)';
      ctx.beginPath();
      for (let angle = 0; angle <= Math.PI * 2; angle += 0.05) {
        const p = project(Math.cos(angle), 0, Math.sin(angle));
        if (angle === 0) ctx.moveTo(p.x, p.y);
        else ctx.lineTo(p.x, p.y);
      }
      ctx.stroke();
      ctx.setLineDash([]);

      // Draw 3D Coordinate Axes (X: red/pink, Y: green, Z: blue/cyan)
      const drawAxis = (xEnd, yEnd, zEnd, color, label) => {
        const origin = project(0, 0, 0);
        const end = project(xEnd * 1.25, yEnd * 1.25, zEnd * 1.25);
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(origin.x, origin.y);
        ctx.lineTo(end.x, end.y);
        ctx.stroke();

        ctx.fillStyle = color;
        ctx.font = 'bold 11px Fira Code, monospace';
        ctx.fillText(label, end.x + 4, end.y + 4);
      };

      drawAxis(1, 0, 0, '#fb7185', '+X');
      drawAxis(0, 1, 0, '#4ade80', '+Y');
      drawAxis(0, 0, 1, '#38bdf8', '+Z |0⟩');
      drawAxis(0, 0, -1, '#94a3b8', '-Z |1⟩');

      // Draw State Vector Arrow
      const origin = project(0, 0, 0);
      const tip = project(x, y, z);

      // Shadow projection on XY plane
      const shadow = project(x, y, 0);
      ctx.strokeStyle = 'rgba(0, 242, 254, 0.22)';
      ctx.lineWidth = 1;
      ctx.setLineDash([2, 2]);
      ctx.beginPath();
      ctx.moveTo(origin.x, origin.y);
      ctx.lineTo(shadow.x, shadow.y);
      ctx.lineTo(tip.x, tip.y);
      ctx.stroke();
      ctx.setLineDash([]);

      // Main Vector
      ctx.strokeStyle = '#00f2fe';
      ctx.lineWidth = 3.5;
      ctx.shadowColor = 'rgba(0, 242, 254, 0.8)';
      ctx.shadowBlur = 12;
      ctx.beginPath();
      ctx.moveTo(origin.x, origin.y);
      ctx.lineTo(tip.x, tip.y);
      ctx.stroke();
      ctx.shadowBlur = 0;

      // Vector Tip Sphere
      ctx.fillStyle = '#ffffff';
      ctx.beginPath();
      ctx.arc(tip.x, tip.y, 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = '#00f2fe';
      ctx.lineWidth = 2;
      ctx.stroke();
    };

    render();
  }, [rotX, rotY, x, y, z]);

  // Mouse interaction for rotating sphere
  const handleMouseDown = (e) => {
    isDraggingRef.current = true;
    lastMousePosRef.current = { x: e.clientX, y: e.clientY };
  };

  const handleMouseMove = (e) => {
    if (!isDraggingRef.current) return;
    const deltaX = e.clientX - lastMousePosRef.current.x;
    const deltaY = e.clientY - lastMousePosRef.current.y;
    lastMousePosRef.current = { x: e.clientX, y: e.clientY };

    setRotY((prev) => prev + deltaX * 0.01);
    setRotX((prev) => prev - deltaY * 0.01);
  };

  const handleMouseUp = () => {
    isDraggingRef.current = false;
  };

  return (
    <div className="bloch-sphere-card glass-card">
      <div className="bloch-header">
        <div className="title-row">
          <Compass size={16} className="text-cyan-400" />
          <h3 className="card-title">3D Bloch Sphere Representation</h3>
        </div>

        {/* Qubit Selector Tabs */}
        <div className="qubit-tabs">
          {Array.from({ length: numQubits }).map((_, q) => (
            <button
              key={q}
              className={`qubit-tab-btn ${activeQubit === q ? 'active' : ''}`}
              onClick={() => setActiveQubit(q)}
            >
              q{q}
            </button>
          ))}
        </div>
      </div>

      <div className="bloch-content-grid">
        <div className="canvas-wrapper">
          <canvas
            ref={canvasRef}
            width={280}
            height={280}
            className="bloch-canvas"
            onMouseDown={handleMouseDown}
            onMouseMove={handleMouseMove}
            onMouseUp={handleMouseUp}
            onMouseLeave={handleMouseUp}
            title="Drag with mouse to rotate in 3D"
          />
          <span className="drag-hint">
            <Rotate3d size={12} /> Drag to rotate 3D sphere
          </span>
        </div>

        <div className="bloch-coordinates-panel">
          <div className="coords-header">Reduced State Coordinates (q{activeQubit})</div>

          <div className="coord-metric-row">
            <span className="coord-label">Bloch Vector (X, Y, Z):</span>
            <div className="coord-tags">
              <span className="coord-tag tag-x">X: {x.toFixed(4)}</span>
              <span className="coord-tag tag-y">Y: {y.toFixed(4)}</span>
              <span className="coord-tag tag-z">Z: {z.toFixed(4)}</span>
            </div>
          </div>

          <div className="coord-metric-row">
            <span className="coord-label">Spherical Angles:</span>
            <div className="coord-tags">
              {isUndefined || rawTheta === null || rawTheta === undefined ? (
                <span className="coord-tag">θ: N/A</span>
              ) : (
                <span className="coord-tag">θ: {(rawTheta / Math.PI).toFixed(3)}π ({(rawTheta * 180 / Math.PI).toFixed(1)}°)</span>
              )}
              {isUndefined || rawPhi === null || rawPhi === undefined ? (
                <span className="coord-tag">ϕ: N/A</span>
              ) : (
                <span className="coord-tag">ϕ: {(rawPhi / Math.PI).toFixed(3)}π ({(rawPhi * 180 / Math.PI).toFixed(1)}°)</span>
              )}
            </div>
          </div>

          <div className="coord-metric-row">
            <span className="coord-label">Bloch Vector Length |r|:</span>
            <div className="purity-indicator">
              <div className="purity-bar-bg">
                <div className="purity-bar-fill" style={{ width: `${(Math.min(1, vectorLength) * 100).toFixed(1)}%` }} />
              </div>
              <span className="purity-val">{vectorLength.toFixed(4)} {vectorLength > 0.99 ? '(Pure State)' : '(Entangled / Mixed)'}</span>
            </div>
          </div>

          <div className="coord-metric-row">
            <span className="coord-label">Reduced-State Purity (Tr(ρ²)):</span>
            <div className="purity-indicator">
              <span className="purity-val text-green-400">{reducedPurity.toFixed(4)}</span>
            </div>
          </div>

          <div className="bloch-pole-legend">
            <div className="pole-item"><span className="pole-dot north" /> North Pole: |0⟩ (Z = +1)</div>
            <div className="pole-item"><span className="pole-dot south" /> South Pole: |1⟩ (Z = -1)</div>
            <div className="pole-item"><span className="pole-dot equator" /> Equator: Superpositions (|+⟩, |-⟩)</div>
          </div>
        </div>
      </div>

      <style>{`
        .bloch-sphere-card {
          padding: 16px;
          display: flex;
          flex-direction: column;
          gap: 16px;
        }

        .bloch-sphere-card {
          background: #0b1022;
          border: 1px solid rgba(148, 163, 184, 0.2);
          color: #f1f5f9;
        }

        .bloch-sphere-card .card-title {
          color: #f1f5f9;
        }

        .bloch-sphere-card .text-cyan-400 {
          color: #00f2fe;
        }

        .bloch-header {
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding-bottom: 10px;
          border-bottom: 1px solid rgba(148, 163, 184, 0.14);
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

        .qubit-tabs {
          display: flex;
          align-items: center;
          gap: 4px;
          background: rgba(255, 255, 255, 0.03);
          padding: 3px;
          border-radius: var(--radius-sm);
          border: 1px solid var(--border-subtle);
        }

        .qubit-tab-btn {
          padding: 4px 10px;
          border-radius: var(--radius-sm);
          font-family: var(--font-mono);
          font-size: 12px;
          font-weight: 600;
          color: #94a3b8;
          transition: all var(--transition-fast);
        }

        .qubit-tab-btn:hover {
          color: #f1f5f9;
        }

        .qubit-tab-btn.active {
          background: rgba(0, 242, 254, 0.15);
          color: #00f2fe;
          border: 1px solid rgba(0, 242, 254, 0.35);
        }

        .bloch-content-grid {
          display: grid;
          grid-template-columns: 280px 1fr;
          gap: 20px;
          align-items: center;
        }

        .canvas-wrapper {
          display: flex;
          flex-direction: column;
          align-items: center;
          position: relative;
        }

        .bloch-canvas {
          cursor: grab;
          border-radius: var(--radius-md);
          background: #050814;
          border: 1px solid rgba(148, 163, 184, 0.18);
        }

        .bloch-canvas:active {
          cursor: grabbing;
        }

        .drag-hint {
          display: flex;
          align-items: center;
          gap: 4px;
          font-size: 11px;
          color: #94a3b8;
          margin-top: 6px;
        }

        .bloch-coordinates-panel {
          display: flex;
          flex-direction: column;
          gap: 12px;
        }

        .coords-header {
          font-size: 13px;
          font-weight: 700;
          color: #00f2fe;
        }

        .coord-metric-row {
          display: flex;
          flex-direction: column;
          gap: 6px;
        }

        .coord-label {
          font-size: 11.5px;
          color: #94a3b8;
          font-weight: 600;
        }

        .coord-tags {
          display: flex;
          flex-wrap: wrap;
          gap: 6px;
        }

        .coord-tag {
          font-family: var(--font-mono);
          font-size: 12px;
          font-weight: 600;
          padding: 4px 8px;
          border-radius: var(--radius-sm);
          background: rgba(255, 255, 255, 0.05);
          border: 1px solid rgba(148, 163, 184, 0.18);
          color: #f1f5f9;
        }

        .tag-x { border-color: rgba(251, 113, 133, 0.35); color: #fb7185; }
        .tag-y { border-color: rgba(74, 222, 128, 0.35); color: #4ade80; }
        .tag-z { border-color: rgba(56, 189, 248, 0.35); color: #38bdf8; }

        .purity-indicator {
          display: flex;
          align-items: center;
          gap: 10px;
        }

        .purity-bar-bg {
          flex: 1;
          height: 6px;
          background: rgba(255, 255, 255, 0.08);
          border-radius: 3px;
          overflow: hidden;
        }

        .purity-bar-fill {
          height: 100%;
          background: linear-gradient(135deg, #00f2fe 0%, #4facfe 100%);
          border-radius: 3px;
        }

        .purity-val {
          font-family: var(--font-mono);
          font-size: 11.5px;
          font-weight: 600;
          color: #cbd5e1;
        }

        .bloch-pole-legend {
          display: flex;
          flex-direction: column;
          gap: 4px;
          padding-top: 8px;
          border-top: 1px solid rgba(148, 163, 184, 0.14);
          font-size: 11px;
          color: #94a3b8;
        }

        .pole-item {
          display: flex;
          align-items: center;
          gap: 6px;
        }

        .pole-dot {
          width: 8px;
          height: 8px;
          border-radius: 50%;
        }

        .pole-dot.north { background: #38bdf8; }
        .pole-dot.south { background: #64748b; }
        .pole-dot.equator { background: #00f2fe; }

        @media (max-width: 900px) {
          .bloch-content-grid {
            grid-template-columns: 1fr;
          }
        }
      `}</style>
    </div>
  );
};
