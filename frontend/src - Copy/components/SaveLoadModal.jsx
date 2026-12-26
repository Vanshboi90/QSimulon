import React, { useState } from 'react';
import { Save, FolderOpen, X, Download, Upload, FileText, Check } from 'lucide-react';
import { useToast } from './Toast';

export const SaveLoadModal = ({
  isOpen,
  mode = 'save', // 'save' | 'load'
  onClose,
  circuitData,
  onSaveBackend,
  onLoadBackend,
  onLoadLocalCircuit,
}) => {
  const { showToast } = useToast();
  const [filename, setFilename] = useState('my_quantum_circuit.json');
  const [isSubmitting, setIsSubmitting] = useState(false);

  if (!isOpen) return null;

  const isSave = mode === 'save';

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!filename.trim()) {
      showToast('Please enter a valid filename.', 'warning');
      return;
    }

    const cleanName = filename.trim().endsWith('.json') ? filename.trim() : `${filename.trim()}.json`;
    setIsSubmitting(true);

    try {
      if (isSave) {
        await onSaveBackend(cleanName);
        showToast(`Circuit saved successfully as "${cleanName}"!`, 'success');
        onClose();
      } else {
        await onLoadBackend(cleanName);
        showToast(`Circuit "${cleanName}" loaded successfully!`, 'success');
        onClose();
      }
    } catch (err) {
      showToast(err.message || 'Operation failed', 'error');
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleDownloadLocal = () => {
    if (!circuitData) return;
    const cleanName = filename.trim().endsWith('.json') ? filename.trim() : `${filename.trim()}.json`;
    const jsonStr = JSON.stringify(circuitData, null, 2);
    const blob = new Blob([jsonStr], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = cleanName;
    a.click();
    URL.revokeObjectURL(url);
    showToast('Downloaded circuit JSON to disk!', 'success');
  };

  const handleFileUpload = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onload = (event) => {
      try {
        const parsed = JSON.parse(event.target?.result);
        if (!parsed.operations || parsed.num_qubits === undefined) {
          throw new Error('Invalid circuit JSON schema');
        }
        onLoadLocalCircuit(parsed);
        showToast(`Loaded "${file.name}" successfully!`, 'success');
        onClose();
      } catch (err) {
        showToast(`Failed to parse file: ${err.message}`, 'error');
      }
    };
    reader.readAsText(file);
  };

  return (
    <div className="modal-backdrop animate-fade-in" onClick={onClose}>
      <div className="saveload-modal-card glass-card-glow" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div className="modal-title-row">
            {isSave ? (
              <Save size={18} className="text-cyan-400" />
            ) : (
              <FolderOpen size={18} className="text-purple-400" />
            )}
            <h3 className="modal-title">
              {isSave ? 'Save Quantum Circuit' : 'Load Saved Circuit'}
            </h3>
          </div>
          <button className="modal-close-btn" onClick={onClose}>
            <X size={16} />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="modal-body">
          <p className="modal-info-text">
            {isSave
              ? 'Save this circuit to the Flask server filesystem (saved_circuits/) or download a local JSON copy.'
              : 'Enter a saved filename from saved_circuits/ or pick a local .json circuit file from your computer.'}
          </p>

          <div className="input-group">
            <label className="input-label">Circuit Filename:</label>
            <div className="filename-input-row">
              <FileText size={16} className="text-muted" />
              <input
                type="text"
                className="filename-text-input"
                value={filename}
                onChange={(e) => setFilename(e.target.value)}
                placeholder="my_circuit.json"
                autoFocus
              />
            </div>
          </div>

          <div className="modal-secondary-actions">
            {isSave ? (
              <button
                type="button"
                className="btn-secondary btn-sm"
                onClick={handleDownloadLocal}
                title="Download JSON directly to your computer"
              >
                <Download size={14} />
                <span>Download Local JSON</span>
              </button>
            ) : (
              <label className="btn-secondary btn-sm upload-file-btn" title="Choose local JSON file">
                <Upload size={14} />
                <span>Browse Local File...</span>
                <input
                  type="file"
                  accept=".json,application/json"
                  onChange={handleFileUpload}
                  style={{ display: 'none' }}
                />
              </label>
            )}
          </div>

          <div className="modal-footer">
            <button type="button" className="btn-secondary" onClick={onClose}>
              Cancel
            </button>
            <button type="submit" className="btn-primary" disabled={isSubmitting}>
              {isSubmitting ? (
                <span>Processing...</span>
              ) : isSave ? (
                <>
                  <Save size={16} />
                  <span>Save to Server</span>
                </>
              ) : (
                <>
                  <FolderOpen size={16} />
                  <span>Load from Server</span>
                </>
              )}
            </button>
          </div>
        </form>
      </div>

      <style>{`
        .modal-backdrop {
          position: fixed;
          inset: 0;
          background: rgba(4, 7, 18, 0.75);
          backdrop-filter: blur(8px);
          display: flex;
          align-items: center;
          justify-content: center;
          z-index: 2000;
          padding: 20px;
        }

        .saveload-modal-card {
          width: 100%;
          max-width: 460px;
          background: var(--bg-modal);
          border: 1px solid var(--border-accent);
          border-radius: var(--radius-lg);
          overflow: hidden;
        }

        .modal-header {
          padding: 16px 20px;
          display: flex;
          align-items: center;
          justify-content: space-between;
          border-bottom: 1px solid var(--border-subtle);
        }

        .modal-title-row {
          display: flex;
          align-items: center;
          gap: 10px;
        }

        .modal-title {
          font-size: 16px;
          font-weight: 700;
        }

        .modal-close-btn {
          color: var(--text-muted);
          padding: 4px;
          border-radius: 4px;
        }

        .modal-body {
          padding: 20px;
          display: flex;
          flex-direction: column;
          gap: 16px;
        }

        .modal-info-text {
          font-size: 13px;
          color: var(--text-secondary);
          line-height: 1.45;
        }

        .filename-input-row {
          display: flex;
          align-items: center;
          gap: 8px;
          background: var(--bg-tertiary);
          border: 1px solid var(--border-subtle);
          border-radius: var(--radius-sm);
          padding: 0 12px;
        }

        .filename-text-input {
          flex: 1;
          border: none;
          background: none;
          padding: 10px 0;
          font-family: var(--font-mono);
          font-size: 14px;
          font-weight: 600;
        }

        .filename-text-input:focus {
          box-shadow: none;
        }

        .modal-secondary-actions {
          display: flex;
          align-items: center;
          gap: 10px;
          padding-top: 4px;
        }

        .upload-file-btn {
          cursor: pointer;
        }

        .modal-footer {
          padding-top: 10px;
          display: flex;
          align-items: center;
          justify-content: flex-end;
          gap: 10px;
          border-top: 1px solid var(--border-subtle);
        }
      `}</style>
    </div>
  );
};
