import React, { createContext, useContext, useState, useCallback } from 'react';
import { CheckCircle2, AlertCircle, AlertTriangle, Info, X } from 'lucide-react';

const ToastContext = createContext(null);

export const ToastProvider = ({ children }) => {
  const [toasts, setToasts] = useState([]);

  const showToast = useCallback((message, type = 'info', duration = 3500) => {
    const id = Date.now() + Math.random().toString(36).substr(2, 9);
    setToasts((prev) => [...prev, { id, message, type }]);

    if (duration > 0) {
      setTimeout(() => {
        setToasts((prev) => prev.filter((t) => t.id !== id));
      }, duration);
    }
  }, []);

  const removeToast = useCallback((id) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  return (
    <ToastContext.Provider value={{ showToast }}>
      {children}
      <div className="toast-container">
        {toasts.map((t) => (
          <div key={t.id} className={`toast-item toast-${t.type} animate-fade-in`}>
            <div className="toast-icon">
              {t.type === 'success' && <CheckCircle2 size={18} className="text-green-400" />}
              {t.type === 'error' && <AlertCircle size={18} className="text-rose-400" />}
              {t.type === 'warning' && <AlertTriangle size={18} className="text-amber-400" />}
              {t.type === 'info' && <Info size={18} className="text-cyan-400" />}
            </div>
            <div className="toast-message">{t.message}</div>
            <button className="toast-close" onClick={() => removeToast(t.id)}>
              <X size={14} />
            </button>
          </div>
        ))}
      </div>
      <style>{`
        .toast-container {
          position: fixed;
          bottom: 24px;
          right: 24px;
          display: flex;
          flex-direction: column;
          gap: 10px;
          z-index: 9999;
          max-width: 420px;
          pointer-events: none;
        }
        .toast-item {
          pointer-events: auto;
          display: flex;
          align-items: center;
          gap: 12px;
          padding: 12px 16px;
          border-radius: var(--radius-md);
          background: rgba(13, 20, 42, 0.95);
          backdrop-filter: blur(12px);
          border: 1px solid var(--border-medium);
          box-shadow: var(--shadow-lg);
          color: var(--text-primary);
          font-size: 14px;
        }
        .toast-success {
          border-color: rgba(74, 222, 128, 0.4);
          box-shadow: 0 0 16px rgba(74, 222, 128, 0.15);
        }
        .toast-error {
          border-color: rgba(251, 113, 133, 0.4);
          box-shadow: 0 0 16px rgba(251, 113, 133, 0.2);
        }
        .toast-warning {
          border-color: rgba(251, 191, 36, 0.4);
          box-shadow: 0 0 16px rgba(251, 191, 36, 0.15);
        }
        .toast-info {
          border-color: rgba(0, 242, 254, 0.4);
          box-shadow: 0 0 16px rgba(0, 242, 254, 0.15);
        }
        .toast-message {
          flex: 1;
          word-break: break-word;
        }
        .toast-close {
          color: var(--text-muted);
          display: flex;
          align-items: center;
          justify-content: center;
          padding: 2px;
          border-radius: 4px;
          transition: color var(--transition-fast);
        }
        .toast-close:hover {
          color: var(--text-primary);
        }
      `}</style>
    </ToastContext.Provider>
  );
};

export const useToast = () => {
  const context = useContext(ToastContext);
  if (!context) {
    throw new Error('useToast must be used within a ToastProvider');
  }
  return context;
};
