import React from 'react';
import { Zap, CheckCircle, ArrowDownRight, Layers, Cpu, Check, ShieldAlert } from 'lucide-react';
import { useToast } from './Toast';

export const OptimizationPanel = ({
  optimizationResult,
  isLoading,
  onRunOptimization,
  onApplyOptimization,
}) => {
  const { showToast } = useToast();

  if (isLoading) {
    return (
      <div className="optimizer-loading glass-card">
        <Zap size={32} className="animate-spin text-amber-400" />
        <h3>Optimizing Circuit Passes...</h3>
        <p>Applying Identity removal, Inverse cancellation ($H \cdot H \to I$, $X \cdot X \to I$), and rotation combination.</p>
      </div>
    );
  }

  if (!optimizationResult) {
    return (
      <div className="optimizer-empty glass-card">
        <Zap size={36} className="text-amber-400 opacity-60" />
        <h3>Quantum Circuit Optimizer</h3>
        <p>Identify redundant quantum gates, cancel adjacent inverse operations, and combine continuous angle rotations to reduce depth and errors.</p>
        <button className="btn-primary" onClick={onRunOptimization}>
          <Zap size={16} />
          <span>Run Circuit Optimizer</span>
        </button>
      </div>
    );
  }

  const {
    changed,
    original_gate_count,
    optimized_gate_count,
    gates_removed,
    gates_combined,
    gates_reordered,
    original_depth,
    optimized_depth,
    depth_reduction,
    gate_reduction_percentage,
    depth_reduction_percentage,
    passes_applied,
    circuit,
  } = optimizationResult;

  const handleApply = () => {
    if (!circuit) return;
    onApplyOptimization(circuit);
    showToast('Optimized circuit applied to workspace!', 'success');
  };

  return (
    <div className="optimization-panel-container">
      {/* Header Result Card */}
      <div className="optimizer-header-card glass-card">
        <div className="optimizer-title-group">
          <div className="zap-icon-wrapper">
            <Zap size={22} className="text-amber-400" />
          </div>
          <div>
            <h2 className="optimizer-title">
              {changed ? 'Circuit Optimization Opportunities Found!' : 'Circuit is Already Optimal'}
            </h2>
            <p className="optimizer-desc">
              {changed
                ? `Removed ${gates_removed} redundant gates and combined ${gates_combined} rotation operations.`
                : 'No redundant self-inverse gates or combineable rotations detected in this circuit.'}
            </p>
          </div>
        </div>

        {changed && circuit && (
          <button className="btn-primary btn-apply-opt" onClick={handleApply}>
            <Check size={16} />
            <span>Apply Optimization</span>
          </button>
        )}
      </div>

      {/* Before / After Comparison Grid */}
      <div className="opt-comparison-grid">
        {/* Gate Count Card */}
        <div className="opt-metric-card glass-card">
          <div className="metric-header">
            <Cpu size={16} className="text-cyan-400" />
            <h4>Gate Reduction</h4>
          </div>

          <div className="metric-comparison-row">
            <div className="metric-before">
              <span className="metric-lbl">Original</span>
              <span className="metric-val">{original_gate_count}</span>
            </div>

            <ArrowDownRight size={20} className="text-muted" />

            <div className="metric-after">
              <span className="metric-lbl">Optimized</span>
              <span className="metric-val text-green-400">{optimized_gate_count}</span>
            </div>

            <div className="metric-diff-badge badge-green">
              -{Math.round(gate_reduction_percentage || 0)}%
            </div>
          </div>
        </div>

        {/* Circuit Depth Card */}
        <div className="opt-metric-card glass-card">
          <div className="metric-header">
            <Layers size={16} className="text-purple-400" />
            <h4>Circuit Depth</h4>
          </div>

          <div className="metric-comparison-row">
            <div className="metric-before">
              <span className="metric-lbl">Original Depth</span>
              <span className="metric-val">{original_depth}</span>
            </div>

            <ArrowDownRight size={20} className="text-muted" />

            <div className="metric-after">
              <span className="metric-lbl">Optimized Depth</span>
              <span className="metric-val text-purple-400">{optimized_depth}</span>
            </div>

            <div className="metric-diff-badge badge-purple">
              -{Math.round(depth_reduction_percentage || 0)}%
            </div>
          </div>
        </div>
      </div>

      {/* Passes Breakdown & Pass Details */}
      <div className="opt-details-card glass-card">
        <h4>Optimization Passes Applied</h4>

        <div className="passes-grid">
          <div className={`pass-item ${gates_removed > 0 ? 'pass-active' : 'pass-idle'}`}>
            <div className="pass-title-row">
              <CheckCircle size={15} />
              <span>Inverse & Identity Cancellation</span>
            </div>
            <p className="pass-desc">
              Identifies self-inverse gates ($H \cdot H \to I$, $X \cdot X \to I$, $Z \cdot Z \to I$, $CNOT \cdot CNOT \to I$).
            </p>
            <span className="pass-count-tag">{gates_removed} gates eliminated</span>
          </div>

          <div className={`pass-item ${gates_combined > 0 ? 'pass-active' : 'pass-idle'}`}>
            <div className="pass-title-row">
              <CheckCircle size={15} />
              <span>Rotation Angle Merging</span>
            </div>
            <p className="pass-desc">
              Combines consecutive single-qubit rotations around identical axes ($R_z(\theta_1) \cdot R_z(\theta_2) \to R_z(\theta_1+\theta_2)$).
            </p>
            <span className="pass-count-tag">{gates_combined} gates combined</span>
          </div>

          <div className={`pass-item ${gates_reordered > 0 ? 'pass-active' : 'pass-idle'}`}>
            <div className="pass-title-row">
              <CheckCircle size={15} />
              <span>Independent Gate Reordering</span>
            </div>
            <p className="pass-desc">
              Re-arranges non-overlapping quantum gates into parallel execution layers to minimize depth.
            </p>
            <span className="pass-count-tag">{gates_reordered} gates reordered</span>
          </div>
        </div>
      </div>

      <style>{`
        .optimization-panel-container {
          display: flex;
          flex-direction: column;
          gap: 16px;
        }

        .optimizer-header-card {
          padding: 20px 24px;
          display: flex;
          align-items: center;
          justify-content: space-between;
          border-radius: var(--radius-lg);
          border-color: rgba(251, 191, 36, 0.3);
          flex-wrap: wrap;
          gap: 16px;
        }

        .optimizer-title-group {
          display: flex;
          align-items: center;
          gap: 16px;
        }

        .zap-icon-wrapper {
          width: 44px;
          height: 44px;
          border-radius: var(--radius-md);
          background: rgba(251, 191, 36, 0.12);
          border: 1px solid rgba(251, 191, 36, 0.35);
          display: flex;
          align-items: center;
          justify-content: center;
          flex-shrink: 0;
        }

        .optimizer-title {
          font-size: 17px;
          font-weight: 800;
        }

        .optimizer-desc {
          font-size: 13px;
          color: var(--text-secondary);
          margin-top: 3px;
        }

        .btn-apply-opt {
          padding: 10px 22px;
          font-size: 14px;
        }

        .opt-comparison-grid {
          display: grid;
          grid-template-columns: 1fr 1fr;
          gap: 16px;
        }

        .opt-metric-card {
          padding: 18px;
          display: flex;
          flex-direction: column;
          gap: 14px;
        }

        .metric-header {
          display: flex;
          align-items: center;
          gap: 8px;
          padding-bottom: 8px;
          border-bottom: 1px solid var(--border-subtle);
        }

        .metric-header h4 {
          font-size: 14px;
          font-weight: 700;
        }

        .metric-comparison-row {
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding: 8px 12px;
          background: rgba(255, 255, 255, 0.02);
          border-radius: var(--radius-md);
          border: 1px solid var(--border-subtle);
        }

        .metric-before, .metric-after {
          display: flex;
          flex-direction: column;
        }

        .metric-lbl {
          font-size: 11px;
          color: var(--text-muted);
          font-weight: 600;
        }

        .metric-val {
          font-family: var(--font-mono);
          font-size: 22px;
          font-weight: 800;
        }

        .metric-diff-badge {
          font-family: var(--font-mono);
          font-size: 13px;
          font-weight: 800;
          padding: 4px 10px;
          border-radius: var(--radius-full);
        }

        .opt-details-card {
          padding: 18px;
          display: flex;
          flex-direction: column;
          gap: 14px;
        }

        .opt-details-card h4 {
          font-size: 14px;
          font-weight: 700;
        }

        .passes-grid {
          display: grid;
          grid-template-columns: repeat(3, 1fr);
          gap: 12px;
        }

        .pass-item {
          padding: 14px;
          border-radius: var(--radius-md);
          background: rgba(255, 255, 255, 0.02);
          border: 1px solid var(--border-subtle);
          display: flex;
          flex-direction: column;
          gap: 8px;
        }

        .pass-active {
          border-color: rgba(74, 222, 128, 0.35);
          background: rgba(74, 222, 128, 0.04);
        }

        .pass-active .pass-title-row {
          color: var(--green-400);
        }

        .pass-idle {
          opacity: 0.6;
        }

        .pass-title-row {
          display: flex;
          align-items: center;
          gap: 8px;
          font-size: 13px;
          font-weight: 700;
          color: var(--text-primary);
        }

        .pass-desc {
          font-size: 11.5px;
          color: var(--text-muted);
          line-height: 1.4;
        }

        .pass-count-tag {
          font-family: var(--font-mono);
          font-size: 11px;
          font-weight: 700;
          color: var(--cyan-400);
          margin-top: auto;
        }

        .optimizer-loading, .optimizer-empty {
          padding: 60px 20px;
          display: flex;
          flex-direction: column;
          align-items: center;
          justify-content: center;
          gap: 14px;
          text-align: center;
          color: var(--text-secondary);
        }

        @media (max-width: 900px) {
          .opt-comparison-grid, .passes-grid {
            grid-template-columns: 1fr;
          }
        }
      `}</style>
    </div>
  );
};
