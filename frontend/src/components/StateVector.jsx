import React, { useState } from 'react';
import { Layers, Copy, Check, Activity } from 'lucide-react';
import { useToast } from './Toast';

export const StateVector = ({ statevector, probabilities, numQubits = 2 }) => {
  const { showToast } = useToast();
  const [copied, setCopied] = useState(false);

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

  const parsedAmplitudes = amplitudes.map((amp, i) => {
    const bin = i.toString(2).padStart(numQubits, '0');
    const re = typeof amp === 'object' ? Number(amp.re || 0) : Number(amp);
    const im = typeof amp === 'object' ? Number(amp.im || 0) : 0;
    const mag = Math.sqrt(re * re + im * im);
    const prob = probabilities && probabilities[bin] !== undefined ? probabilities[bin] : mag * mag;
    const phaseRad = Math.atan2(im, re);
    const phaseDeg = ((phaseRad * 180) / Math.PI + 360) % 360;
    return { index: i, bin, re, im, mag, prob, phaseRad, phaseDeg };
  });

  // Non-zero terms for Ket State Dirac equation display
  const nonZeroTerms = parsedAmplitudes.filter((a) => a.mag > 1e-4);

  const ketTerms = nonZeroTerms.map((term, idx) => {
    const isFirst = idx === 0;
    let sign = '+';
    let valStr = '';

    if (Math.abs(term.im) < 1e-4) {
      const realVal = term.re;
      if (isFirst) {
        valStr = realVal.toFixed(3);
      } else {
        if (realVal < 0) {
          sign = '-';
          valStr = Math.abs(realVal).toFixed(3);
        } else {
          sign = '+';
          valStr = realVal.toFixed(3);
        }
      }
    } else if (Math.abs(term.re) < 1e-4) {
      const imagVal = term.im;
      if (isFirst) {
        valStr = `${imagVal.toFixed(3)}i`;
      } else {
        if (imagVal < 0) {
          sign = '-';
          valStr = `${Math.abs(imagVal).toFixed(3)}i`;
        } else {
          sign = '+';
          valStr = `${imagVal.toFixed(3)}i`;
        }
      }
    } else {
      const reStr = term.re.toFixed(3);
      const imSign = term.im >= 0 ? '+' : '-';
      const imStr = Math.abs(term.im).toFixed(3);
      valStr = `(${reStr}${imSign}${imStr}i)`;
      if (!isFirst && term.re < 0) {
        sign = '-';
      }
    }

    return {
      bin: term.bin,
      sign,
      val: valStr,
    };
  });

  const copyStatevector = () => {
    const text = parsedAmplitudes
      .map(({ bin, re, im }) => {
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
          <Layers size={18} className="text-cyan-400" />
          <h3 className="card-title">State Vector & Amplitudes</h3>
          <span className="badge badge-cyan">{dim} Amplitudes</span>
        </div>

        <button className="btn-secondary btn-sm" onClick={copyStatevector} title="Copy statevector values">
          {copied ? <Check size={14} className="text-green-400" /> : <Copy size={14} />}
          <span>{copied ? 'Copied' : 'Copy'}</span>
        </button>
      </div>

      {/* Prominent Ket State Expression Box (matching user request image) */}
      <div className="ket-state-box glass-card">
        <span className="ket-state-prefix">Ket State |Ψ⟩ = </span>
        <span className="ket-state-expression">
          {ketTerms.length > 0 ? (
            ketTerms.map((t, idx) => (
              <React.Fragment key={idx}>
                {idx > 0 && <span className="ket-operator"> {t.sign} </span>}
                <span className="ket-term-val">{t.val}</span>
                <span className="ket-term-ket">|{t.bin}⟩</span>
              </React.Fragment>
            ))
          ) : (
            <span className="ket-term-val">0</span>
          )}
        </span>
      </div>

      {/* Detailed Basis State Data Table */}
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
            {parsedAmplitudes.map(({ bin, re, im, mag, prob, phaseRad, phaseDeg }) => {
              const isZero = mag < 1e-6;

              return (
                <tr key={bin} className={isZero ? 'row-zero' : 'row-active'}>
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
          padding: 20px;
          display: flex;
          flex-direction: column;
          gap: 16px;
        }

        .statevector-header {
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding-bottom: 12px;
          border-bottom: 1px solid var(--border-subtle);
        }

        .title-group {
          display: flex;
          align-items: center;
          gap: 10px;
        }

        .card-title {
          font-size: 16px;
          font-weight: 700;
        }

        /* Ket State Box (Dirac Notation Display) */
        .ket-state-box {
          background: rgba(13, 19, 42, 0.7);
          border: 1px solid rgba(0, 242, 254, 0.25);
          border-radius: var(--radius-md);
          padding: 16px 20px;
          display: flex;
          align-items: center;
          gap: 8px;
          flex-wrap: wrap;
          font-family: var(--font-mono);
          font-size: 16px;
          line-height: 1.5;
          box-shadow: inset 0 0 16px rgba(0, 242, 254, 0.05);
        }

        .ket-state-prefix {
          color: var(--text-muted);
          font-weight: 700;
          user-select: none;
        }

        .ket-state-expression {
          display: inline-flex;
          align-items: center;
          flex-wrap: wrap;
          gap: 2px;
        }

        .ket-operator {
          color: var(--cyan-400);
          font-weight: 700;
        }

        .ket-term-val {
          color: var(--cyan-400);
          font-weight: 700;
        }

        .ket-term-ket {
          color: var(--cyan-400);
          font-weight: 700;
        }

        /* Table Styles */
        .statevector-table-container {
          overflow-x: auto;
          max-height: 260px;
          overflow-y: auto;
          border: 1px solid var(--border-subtle);
          border-radius: var(--radius-md);
        }

        .statevector-table {
          width: 100%;
          border-collapse: collapse;
          font-size: 13px;
        }

        .statevector-table th {
          text-align: left;
          padding: 10px 14px;
          font-size: 11px;
          font-weight: 700;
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
          padding: 10px 14px;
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
          padding: 3px 8px;
          border-radius: 4px;
          border: 1px solid rgba(0, 242, 254, 0.2);
        }

        .prob-bar-wrapper {
          display: flex;
          align-items: center;
          gap: 10px;
        }

        .prob-mini-bar {
          height: 6px;
          border-radius: 3px;
          background: var(--gradient-quantum);
          box-shadow: 0 0 8px rgba(0, 242, 254, 0.4);
          min-width: 2px;
        }

        .prob-pct {
          font-size: 12px;
          font-weight: 600;
          color: var(--cyan-400);
          min-width: 44px;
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
