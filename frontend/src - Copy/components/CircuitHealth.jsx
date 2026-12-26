import React from 'react';
import { 
  Sparkles, 
  CheckCircle2, 
  AlertTriangle, 
  AlertCircle, 
  ShieldCheck, 
  Activity, 
  Layers, 
  ArrowRight,
  RefreshCw,
  Cpu
} from 'lucide-react';

export const CircuitHealth = ({ 
  healthReport, 
  isLoading, 
  onRunAnalysis,
  useAi,
  setUseAi
}) => {
  if (isLoading) {
    return (
      <div className="health-card-loading glass-card">
        <div className="health-spinner-wrapper">
          <Sparkles size={32} className="animate-spin text-purple-400" />
        </div>
        <h3>Analyzing Circuit Health with AI & Rule Engine...</h3>
        <p>Evaluating structural invariants, gate depth, qubit utilization, and quantum complexity metrics.</p>
      </div>
    );
  }

  if (!healthReport || !healthReport.sections) {
    return (
      <div className="health-card-empty glass-card">
        <Sparkles size={36} className="text-purple-400 opacity-60" />
        <h3>AI Circuit Health & Diagnostics</h3>
        <p>Analyze your quantum circuit to get a comprehensive health score, structural recommendations, and complexity insights.</p>
        <button className="btn-purple" onClick={() => onRunAnalysis(useAi)}>
          <Sparkles size={16} />
          <span>Run AI Circuit Analysis</span>
        </button>
      </div>
    );
  }

  const { sections, dashboard_summary } = healthReport;
  const healthOverview = sections.health_overview || {};
  const score = healthOverview.score ?? dashboard_summary?.score ?? 100;
  const status = healthOverview.status ?? dashboard_summary?.status ?? 'Good';
  const summary = healthOverview.summary ?? 'Circuit structure evaluated successfully.';

  const strengths = sections.strengths || [];
  const issues = sections.issues || [];
  const warnings = sections.warnings || [];
  const recommendations = sections.recommendations || [];
  const gateAnalysis = sections.gate_analysis || {};
  const complexity = sections.complexity_analysis || {};

  // Score color formatting
  const getScoreColor = (val) => {
    if (val >= 85) return 'var(--green-400)';
    if (val >= 70) return 'var(--cyan-400)';
    if (val >= 50) return 'var(--amber-400)';
    return 'var(--rose-400)';
  };

  return (
    <div className="circuit-health-container">
      {/* Header with Score Banner */}
      <div className="health-header-card glass-card">
        <div className="health-score-gauge-group">
          <div className="score-circle-wrapper" style={{ borderColor: getScoreColor(score) }}>
            <span className="score-number" style={{ color: getScoreColor(score) }}>{Math.round(score)}</span>
            <span className="score-total">/100</span>
          </div>

          <div className="health-status-meta">
            <div className="status-title-row">
              <h2 className="health-title">QuantumSim Health Score</h2>
              <span className={`badge ${score >= 80 ? 'badge-green' : score >= 60 ? 'badge-cyan' : 'badge-amber'}`}>
                {status}
              </span>
            </div>
            <p className="health-summary-text">{summary}</p>
          </div>
        </div>

        <div className="health-actions-bar">
          <label className="ai-toggle-label" title="Enable AI provider for enhanced natural language findings">
            <input
              type="checkbox"
              checked={useAi}
              onChange={(e) => setUseAi(e.target.checked)}
            />
            <span>AI Provider Enhanced</span>
          </label>

          <button className="btn-secondary btn-sm" onClick={() => onRunAnalysis(useAi)} title="Re-run health analysis">
            <RefreshCw size={14} />
            <span>Re-Analyze</span>
          </button>
        </div>
      </div>

      {/* Grid of Findings & Recommendations */}
      <div className="health-grid-layout">
        {/* Strengths & Issues Column */}
        <div className="health-column">
          {/* Strengths */}
          <div className="health-subcard glass-card">
            <div className="subcard-header">
              <CheckCircle2 size={16} className="text-green-400" />
              <h4>Circuit Strengths ({strengths.length})</h4>
            </div>
            {strengths.length === 0 ? (
              <p className="empty-section-text">No distinct strengths noted.</p>
            ) : (
              <ul className="findings-list strengths-list">
                {strengths.map((item, idx) => (
                  <li key={idx} className="finding-item strength-item">
                    <CheckCircle2 size={14} className="text-green-400 flex-shrink-0" />
                    <span>{item}</span>
                  </li>
                ))}
              </ul>
            )}
          </div>

          {/* Issues & Warnings */}
          <div className="health-subcard glass-card">
            <div className="subcard-header">
              <AlertTriangle size={16} className="text-amber-400" />
              <h4>Warnings & Issues ({warnings.length + issues.length})</h4>
            </div>
            {warnings.length === 0 && issues.length === 0 ? (
              <div className="clean-circuit-badge">
                <ShieldCheck size={16} className="text-green-400" />
                <span>Zero structural issues or validation warnings detected!</span>
              </div>
            ) : (
              <ul className="findings-list issues-list">
                {issues.map((item, idx) => (
                  <li key={`iss-${idx}`} className="finding-item issue-item">
                    <AlertCircle size={14} className="text-rose-400 flex-shrink-0" />
                    <span>{item}</span>
                  </li>
                ))}
                {warnings.map((item, idx) => (
                  <li key={`warn-${idx}`} className="finding-item warning-item">
                    <AlertTriangle size={14} className="text-amber-400 flex-shrink-0" />
                    <span>{typeof item === 'object' ? item.message || JSON.stringify(item) : item}</span>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>

        {/* Actionable Recommendations & Complexity Column */}
        <div className="health-column">
          {/* Recommendations */}
          <div className="health-subcard glass-card">
            <div className="subcard-header">
              <Sparkles size={16} className="text-purple-400" />
              <h4>Actionable Recommendations ({recommendations.length})</h4>
            </div>
            {recommendations.length === 0 ? (
              <p className="empty-section-text">Circuit is optimally structured. No immediate recommendations.</p>
            ) : (
              <div className="recommendations-list">
                {recommendations.map((rec, idx) => (
                  <div key={idx} className="recommendation-card">
                    <div className="rec-title-row">
                      <span className="rec-title">{rec.title}</span>
                      <span className={`badge ${rec.severity === 'high' ? 'badge-rose' : 'badge-purple'}`}>
                        {rec.severity || 'Advice'}
                      </span>
                    </div>
                    <p className="rec-desc">{rec.description}</p>
                    {rec.suggested_action && (
                      <div className="rec-action-badge">
                        <ArrowRight size={13} className="text-cyan-400" />
                        <span>{rec.suggested_action}</span>
                      </div>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Structural Gate Breakdown */}
          <div className="health-subcard glass-card">
            <div className="subcard-header">
              <Cpu size={16} className="text-cyan-400" />
              <h4>Structural Gate Statistics</h4>
            </div>
            <div className="stats-breakdown-grid">
              <div className="stat-box">
                <span className="stat-name">Total Gates</span>
                <span className="stat-number">{gateAnalysis.gate_count ?? 0}</span>
              </div>
              <div className="stat-box">
                <span className="stat-name">Circuit Depth</span>
                <span className="stat-number">{gateAnalysis.circuit_depth ?? 0}</span>
              </div>
              <div className="stat-box">
                <span className="stat-name">Single Qubit</span>
                <span className="stat-number">{gateAnalysis.single_qubit_gates ?? 0}</span>
              </div>
              <div className="stat-box">
                <span className="stat-name">Multi Qubit</span>
                <span className="stat-number">{gateAnalysis.multi_qubit_gates ?? 0}</span>
              </div>
              <div className="stat-box">
                <span className="stat-name">Active Qubits</span>
                <span className="stat-number">{Array.isArray(gateAnalysis.active_qubits) ? gateAnalysis.active_qubits.length : (gateAnalysis.active_qubits_count ?? gateAnalysis.active_qubits ?? 0)}</span>
              </div>
              <div className="stat-box">
                <span className="stat-name">Qubit Utilization</span>
                <span className="stat-number">{gateAnalysis.utilization_percentage !== undefined && gateAnalysis.utilization_percentage !== null ? `${Math.round(gateAnalysis.utilization_percentage)}%` : '0%'}</span>
              </div>
            </div>
          </div>
        </div>
      </div>

      <style>{`
        .circuit-health-container {
          display: flex;
          flex-direction: column;
          gap: 16px;
        }

        .health-header-card {
          padding: 24px;
          display: flex;
          align-items: center;
          justify-content: space-between;
          border-radius: var(--radius-lg);
          flex-wrap: wrap;
          gap: 20px;
          border-color: rgba(168, 85, 247, 0.3);
        }

        .health-score-gauge-group {
          display: flex;
          align-items: center;
          gap: 20px;
        }

        .score-circle-wrapper {
          width: 84px;
          height: 84px;
          border-radius: 50%;
          border: 4px solid var(--cyan-400);
          display: flex;
          flex-direction: column;
          align-items: center;
          justify-content: center;
          background: rgba(0, 0, 0, 0.4);
          box-shadow: 0 0 24px rgba(0, 242, 254, 0.2);
          flex-shrink: 0;
        }

        .score-number {
          font-family: var(--font-display);
          font-size: 28px;
          font-weight: 900;
          line-height: 1;
        }

        .score-total {
          font-size: 11px;
          color: var(--text-muted);
          font-weight: 600;
        }

        .health-status-meta {
          display: flex;
          flex-direction: column;
          gap: 6px;
        }

        .status-title-row {
          display: flex;
          align-items: center;
          gap: 12px;
        }

        .health-title {
          font-size: 18px;
          font-weight: 800;
        }

        .health-summary-text {
          font-size: 13.5px;
          color: var(--text-secondary);
          max-width: 600px;
          line-height: 1.45;
        }

        .health-actions-bar {
          display: flex;
          align-items: center;
          gap: 14px;
        }

        .ai-toggle-label {
          display: flex;
          align-items: center;
          gap: 6px;
          font-size: 12px;
          color: var(--text-secondary);
          cursor: pointer;
        }

        .ai-toggle-label input[type="checkbox"] {
          accent-color: var(--purple-400);
        }

        .health-grid-layout {
          display: grid;
          grid-template-columns: 1fr 1fr;
          gap: 16px;
        }

        .health-column {
          display: flex;
          flex-direction: column;
          gap: 16px;
        }

        .health-subcard {
          padding: 18px;
          display: flex;
          flex-direction: column;
          gap: 12px;
        }

        .subcard-header {
          display: flex;
          align-items: center;
          gap: 8px;
          padding-bottom: 8px;
          border-bottom: 1px solid var(--border-subtle);
        }

        .subcard-header h4 {
          font-size: 14px;
          font-weight: 700;
        }

        .findings-list {
          list-style: none;
          display: flex;
          flex-direction: column;
          gap: 8px;
        }

        .finding-item {
          display: flex;
          align-items: flex-start;
          gap: 10px;
          font-size: 13px;
          padding: 8px 12px;
          border-radius: var(--radius-sm);
        }

        .strength-item {
          background: rgba(74, 222, 128, 0.06);
          border: 1px solid rgba(74, 222, 128, 0.15);
          color: var(--text-primary);
        }

        .issue-item {
          background: rgba(251, 113, 133, 0.08);
          border: 1px solid rgba(251, 113, 133, 0.2);
          color: var(--text-primary);
        }

        .warning-item {
          background: rgba(251, 191, 36, 0.08);
          border: 1px solid rgba(251, 191, 36, 0.2);
          color: var(--text-primary);
        }

        .clean-circuit-badge {
          display: flex;
          align-items: center;
          gap: 10px;
          padding: 12px;
          background: rgba(74, 222, 128, 0.08);
          border: 1px solid rgba(74, 222, 128, 0.2);
          border-radius: var(--radius-md);
          color: var(--green-400);
          font-size: 13px;
          font-weight: 600;
        }

        .recommendations-list {
          display: flex;
          flex-direction: column;
          gap: 10px;
        }

        .recommendation-card {
          padding: 12px;
          border-radius: var(--radius-md);
          background: rgba(255, 255, 255, 0.02);
          border: 1px solid var(--border-subtle);
          display: flex;
          flex-direction: column;
          gap: 6px;
        }

        .rec-title-row {
          display: flex;
          align-items: center;
          justify-content: space-between;
        }

        .rec-title {
          font-size: 13.5px;
          font-weight: 700;
          color: var(--text-primary);
        }

        .rec-desc {
          font-size: 12px;
          color: var(--text-secondary);
          line-height: 1.4;
        }

        .rec-action-badge {
          display: flex;
          align-items: center;
          gap: 6px;
          font-size: 11.5px;
          font-weight: 600;
          color: var(--cyan-400);
          background: rgba(0, 242, 254, 0.08);
          padding: 4px 8px;
          border-radius: 4px;
          margin-top: 2px;
        }

        .stats-breakdown-grid {
          display: grid;
          grid-template-columns: repeat(3, 1fr);
          gap: 10px;
        }

        .stat-box {
          display: flex;
          flex-direction: column;
          align-items: center;
          padding: 10px;
          background: rgba(255, 255, 255, 0.02);
          border: 1px solid var(--border-subtle);
          border-radius: var(--radius-sm);
        }

        .stat-name {
          font-size: 11px;
          color: var(--text-muted);
          text-align: center;
        }

        .stat-number {
          font-family: var(--font-mono);
          font-size: 16px;
          font-weight: 800;
          color: var(--cyan-400);
          margin-top: 4px;
        }

        .health-card-loading, .health-card-empty {
          padding: 60px 20px;
          display: flex;
          flex-direction: column;
          align-items: center;
          justify-content: center;
          gap: 14px;
          text-align: center;
          color: var(--text-secondary);
        }

        .empty-section-text {
          font-size: 12.5px;
          color: var(--text-muted);
          font-style: italic;
        }

        @media (max-width: 1024px) {
          .health-grid-layout {
            grid-template-columns: 1fr;
          }
        }
      `}</style>
    </div>
  );
};
