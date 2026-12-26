import React, { useState, useEffect } from 'react';
import { Code2, Copy, Check, Download, Layers, FileCode } from 'lucide-react';
import { useToast } from './Toast';
import { api } from '../services/api';

export const CodeExport = ({ circuitData }) => {
  const { showToast } = useToast();
  const [selectedFormat, setSelectedFormat] = useState('qiskit'); // 'qiskit' 
  const [generatedCode, setGeneratedCode] = useState('');
  const [includeMeasurement, setIncludeMeasurement] = useState(true);
  const [copied, setCopied] = useState(false);
  const [isLoading, setIsLoading] = useState(false);

  useEffect(() => {
    if (!circuitData) return;
    generateCode();
  }, [circuitData, selectedFormat, includeMeasurement]);

  const generateCode = async () => {
    if (!circuitData) return;
    setIsLoading(true);

    try {
      if (selectedFormat === 'json') {
        setGeneratedCode(JSON.stringify(circuitData, null, 2));
      }  else if (selectedFormat === 'qasm') {
        // Generate OpenQASM representation
        let qasm = `OPENQASM 2.0;\ninclude "qelib1.inc";\n\nqreg q[${circuitData.num_qubits}];\ncreg c[${circuitData.num_qubits}];\n\n`;
        (circuitData.operations || []).forEach((op) => {
          const name = op.gate_name.toLowerCase();
          if (name === 'cnot' || name === 'cx') {
            qasm += `cx q[${op.controls[0]}], q[${op.targets[0]}];\n`;
          } else if (name === 'cz') {
            qasm += `cz q[${op.controls[0]}], q[${op.targets[0]}];\n`;
          } else if (name === 'swap') {
            qasm += `swap q[${op.targets[0]}], q[${op.targets[1]}];\n`;
          } else if (name === 'rx' || name === 'ry' || name === 'rz') {
            qasm += `${name}(${op.theta?.toFixed(4) || 0}) q[${op.targets[0]}];\n`;
          } else if (name === 'phase' || name === 'p') {
            qasm += `p(${op.theta?.toFixed(4) || 0}) q[${op.targets[0]}];\n`;
          } else {
            qasm += `${name} q[${op.targets[0]}];\n`;
          }
        });
        if (includeMeasurement) {
          qasm += `\nmeasure q -> c;\n`;
        }
        setGeneratedCode(qasm);
      } else {
        // Call backend CodeGenerator endpoint for Qiskit Python
        try {
          const res = await api.exportCircuitCode(circuitData, 'python', includeMeasurement);
          if (res && res.data && res.data.code) {
            setGeneratedCode(res.data.code);
          } else {
            throw new Error('Code export endpoint returned empty code');
          }
        } catch (e) {
          // Fallback Qiskit generator if backend endpoint unreachable
          let qk = `from qiskit import QuantumCircuit, Aer, execute\n\n# Create a Quantum Circuit with ${circuitData.num_qubits} qubits\nqc = QuantumCircuit(${circuitData.num_qubits}${includeMeasurement ? `, ${circuitData.num_qubits}` : ''})\n\n`;
          (circuitData.operations || []).forEach((op) => {
            const name = op.gate_name.toLowerCase();
            if (name === 'cnot' || name === 'cx') {
              qk += `qc.cx(${op.controls[0]}, ${op.targets[0]})\n`;
            } else if (name === 'cz') {
              qk += `qc.cz(${op.controls[0]}, ${op.targets[0]})\n`;
            } else if (name === 'swap') {
              qk += `qc.swap(${op.targets[0]}, ${op.targets[1]})\n`;
            } else if (name === 'rx' || name === 'ry' || name === 'rz') {
              qk += `qc.${name}(${op.theta?.toFixed(4) || 0}, ${op.targets[0]})\n`;
            } else {
              qk += `qc.${name}(${op.targets[0]})\n`;
            }
          });
          if (includeMeasurement) {
            qk += `\nqc.measure_all()\n`;
          }
          qk += `\n# Simulate using Aer statevector simulator\nsimulator = Aer.get_backend('aer_simulator')\nresult = execute(qc, simulator).result()\nprint(result.get_counts())\n`;
          setGeneratedCode(qk);
        }
      }
    } finally {
      setIsLoading(false);
    }
  };

  const handleCopy = () => {
    navigator.clipboard.writeText(generatedCode);
    setCopied(true);
    showToast('Code copied to clipboard!', 'success');
    setTimeout(() => setCopied(false), 2000);
  };

  const handleDownload = () => {
    const ext = selectedFormat === 'json' ? 'json' : selectedFormat === 'qasm' ? 'qasm' : 'py';
    const blob = new Blob([generatedCode], { type: 'text/plain' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `quantum_circuit.${ext}`;
    a.click();
    URL.revokeObjectURL(url);
    showToast(`Downloaded quantum_circuit.${ext}!`, 'success');
  };

  return (
    <div className="code-export-container">
      <div className="code-export-card glass-card">
        <div className="export-header">
          <div className="title-row">
            <Code2 size={18} className="text-cyan-400" />
            <h3 className="card-title">Quantum Circuit Code Generator</h3>
          </div>

          <div className="header-controls">
            {/* Format Selector Pills */}
            <div className="format-pills">
              <button className="format-pill active">
                 Qiskit (Python)
              </button>
            </div>

            {selectedFormat !== 'json' && (
              <label className="measurement-checkbox">
                <input
                  type="checkbox"
                  checked={includeMeasurement}
                  onChange={(e) => setIncludeMeasurement(e.target.checked)}
                />
                <span>Include Measurements</span>
              </label>
            )}

            <div className="btn-group">
              <button className="btn-secondary btn-sm" onClick={handleCopy} title="Copy code">
                {copied ? <Check size={14} className="text-green-400" /> : <Copy size={14} />}
                <span>{copied ? 'Copied' : 'Copy'}</span>
              </button>
              <button className="btn-primary btn-sm" onClick={handleDownload} title="Download file">
                <Download size={14} />
                <span>Download</span>
              </button>
            </div>
          </div>
        </div>

        <div className="code-viewer-wrapper">
          <pre className="code-block">
            <code>{generatedCode || '# No code generated'}</code>
          </pre>
        </div>
      </div>

      <style>{`
        .code-export-container {
          display: flex;
          flex-direction: column;
          gap: 16px;
        }

        .code-export-card {
          padding: 20px;
          display: flex;
          flex-direction: column;
          gap: 16px;
        }

        .export-header {
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding-bottom: 12px;
          border-bottom: 1px solid var(--border-subtle);
          flex-wrap: wrap;
          gap: 12px;
        }

        .title-row {
          display: flex;
          align-items: center;
          gap: 8px;
        }

        .card-title {
          font-size: 16px;
          font-weight: 700;
        }

        .header-controls {
          display: flex;
          align-items: center;
          gap: 12px;
          flex-wrap: wrap;
        }

        .format-pills {
          display: flex;
          align-items: center;
          gap: 4px;
          background: rgba(255, 255, 255, 0.03);
          padding: 3px;
          border-radius: var(--radius-sm);
          border: 1px solid var(--border-subtle);
        }

        .format-pill {
          padding: 5px 12px;
          border-radius: var(--radius-sm);
          font-size: 12px;
          font-weight: 600;
          color: var(--text-muted);
          transition: all var(--transition-fast);
        }

        .format-pill:hover {
          color: var(--text-primary);
        }

        .format-pill.active {
          background: rgba(0, 242, 254, 0.15);
          color: var(--cyan-400);
          border: 1px solid rgba(0, 242, 254, 0.3);
        }

        .measurement-checkbox {
          display: flex;
          align-items: center;
          gap: 6px;
          font-size: 12px;
          color: var(--text-secondary);
          cursor: pointer;
        }

        .measurement-checkbox input {
          accent-color: var(--cyan-400);
        }

        .btn-group {
          display: flex;
          align-items: center;
          gap: 8px;
        }

        .code-viewer-wrapper {
          position: relative;
        }

        .code-block {
          max-height: 480px;
          overflow: auto;
          font-size: 13px;
          line-height: 1.6;
          border-radius: var(--radius-md);
        }
      `}</style>
    </div>
  );
};
