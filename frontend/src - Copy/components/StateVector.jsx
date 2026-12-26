import React from 'react';
import { Layers, Activity, Copy, Check } from 'lucide-react';
import { useToast } from './Toast';

export const StateVector = ({ statevector, probabilities, numQubits = 2 }) => {
  const { showToast } = useToast();
  const [copied, setCopied] = React.useState(false);

  if (!statevector || !statevector.amplitudes) {
    return (
      <div className="statevector-empty glass-card">
        <Activity size={32} className="text-muted" />
        <p>Run simulation to view quantum statevector amplitudes.</p>
      </div>
    );
  }

  const amplitudes = statevector.amplitudes;
  const dim = amplitudes.length;

  const copyStatevector = () => {
    const text = amplitudes
      .map((amp, i) => {
        const bin = i.toString(2).padStart(numQubits, '0');
        const re = typeof amp === 'object' ? amp.re : Number(amp);
        const im = typeof amp === 'object' ? amp.im : 0;
        const sign = im >= 0 ? '+' : '-';
        return `|${bin}⟩: ${re.toFixed(4)} ${sign} ${Math.abs(im).toFixed(4)}i`;
      })
      .join('\n');

    navigator.clipboard.writeText(text);
    setCopied(true);
    showToast('Statevector copied to clipboard!', 'success');
    setTimeout(() => setCopied(false), 2000);
  };

  return (
    <div className="statevector-card glass-card">
      <div className="statevector-header">
        <div className="title-group">
          <Layers size={16} className="text-cyan-400" />
          <h3 className="card-title">Quantum Statevector (|ψ⟩)</h3>
          <span className="badge badge-cyan">{dim} Amplitudes</span>
        </div>

        <button className="btn-secondary btn-sm" onClick={copyStatevector} title="Copy statevector values">
          {copied ? <Check size={14} className="text-green-400" /> : <Copy size={14} />}
          <span>{copied ? 'Copied' : 'Copy'}</span>
        </button>
      </div>

      <div className="statevector-table-container">
        <table className="statevector-table">
          <thead>
            <tr>
              <th>Basis State</th>
              <th>Complex Amplitude (α)</th>
              <th>Magnitude |α|</th>
              <th>Phase (arg α)</th>
              <th>Probability |α|²</th>
            </tr>
          </thead>
          <tbody>
            {amplitudes.map((amp, i) => {
              const bin = i.toString(2).padStart(numQubits, '0');
              const re = typeof amp === 'object' ? amp.re : Number(amp);
              const im = typeof amp === 'object' ? amp.im : 0;
              const mag = Math.sqrt(re * re + im * im);
              const prob = probabilities && probabilities[bin] !== undefined ? probabilities[bin] : mag * mag;
              const phaseRad = Math.atan2(im, re);
              const phaseDeg = ((phaseRad * 180) / Math.PI + 360) % 360;

              const isZero = mag < 1e-6;

              return (
                <tr key={i} className={isZero ? 'row-zero' : 'row-active'}>
                  <td className="basis-cell">
                    <span className="ket-tag">|{bin}⟩</span>
                  </td>
                  <td className="amplitude-cell">
                    {re.toFixed(4)} {im >= 0 ? '+' : '-'} {Math.abs(im).toFixed(4)}i
                  </td>
                  <td className="mag-cell">
                    {mag.toFixed(4)}
                  </td>
                  <td className="phase-cell">
                    {isZero ? '—' : `${phaseDeg.toFixed(1)}° (${(phaseRad / Math.PI).toFixed(2)}π)`}
                  </td>
                  <td className="prob-cell">
                    <div className="prob-bar-wrapper">
                      <div 
                        className="prob-mini-bar" 
                        style={{ width: `${(prob * 100).toFixed(1)}%` }} 
                      />
                      <span className="prob-pct">{(prob * 100).toFixed(1)}%</span>
                    </div>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      <style>{`
        .statevector-card {
          padding: 16px;
          display: flex;
          flex-direction: column;
          gap: 12px;
        }

        .statevector-header {
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding-bottom: 10px;
          border-bottom: 1px solid var(--border-subtle);
        }

        .title-group {
          display: flex;
          align-items: center;
          gap: 8px;
        }

        .card-title {
          font-size: 15px;
          font-weight: 700;
        }

        .statevector-table-container {
          overflow-x: auto;
          max-height: 280px;
          overflow-y: auto;
        }

        .statevector-table {
          width: 100%;
          border-collapse: collapse;
          font-size: 12.5px;
        }

        .statevector-table th {
          text-align: left;
          padding: 8px 12px;
          font-size: 11px;
          font-weight: 600;
          color: var(--text-muted);
          text-transform: uppercase;
          letter-spacing: 0.05em;
          border-bottom: 1px solid var(--border-subtle);
          position: sticky;
          top: 0;
          background: #0d132a;
          z-index: 2;
        }

        .statevector-table td {
          padding: 8px 12px;
          border-bottom: 1px solid rgba(148, 163, 184, 0.06);
          font-family: var(--font-mono);
        }

        .row-zero td {
          opacity: 0.45;
        }

        .row-active td {
          color: var(--text-primary);
        }

        .ket-tag {
          font-size: 13px;
          font-weight: 700;
          color: var(--cyan-400);
          background: rgba(0, 242, 254, 0.08);
          padding: 2px 6px;
          border-radius: 4px;
          border: 1px solid rgba(0, 242, 254, 0.2);
        }

        .prob-bar-wrapper {
          display: flex;
          align-items: center;
          gap: 8px;
        }

        .prob-mini-bar {
          height: 6px;
          border-radius: 3px;
          background: var(--gradient-quantum);
          box-shadow: 0 0 8px rgba(0, 242, 254, 0.4);
          min-width: 2px;
        }

        .prob-pct {
          font-size: 11.5px;
          font-weight: 600;
          color: var(--cyan-400);
          min-width: 42px;
        }

        .statevector-empty {
          padding: 40px;
          display: flex;
          flex-direction: column;
          align-items: center;
          justify-content: center;
          gap: 12px;
          color: var(--text-muted);
          text-align: center;
        }
      `}</style>
    </div>
  );
};
