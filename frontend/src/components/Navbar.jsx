import React from 'react';
import { 
  Atom, 
  Cpu, 
  Sparkles, 
  Zap, 
  Grid, 
  Code2, 
  BookOpen, 
  Info, 
  RefreshCw, 
  Layers,
  ChevronDown,
  Sun,
  Moon
} from 'lucide-react';
import { PRESET_CIRCUITS } from '../utils/presets';

export const Navbar = ({ 
  currentPage, 
  setCurrentPage, 
  backendStatus, 
  backendInfo, 
  checkBackendHealth, 
  onLoadPreset,
  theme = 'light',
  onToggleTheme
}) => {
  const isConnected = backendStatus === 'connected';
  const isChecking = backendStatus === 'checking';

  const navItems = [
    { id: 'home', label: 'Home', icon: Atom },
    { id: 'simulator', label: 'Simulator', icon: Cpu },
    // { id: 'health', label: 'AI Health', icon: Sparkles },
    // { id: 'optimizer', label: 'Optimizer', icon: Zap },
    // { id: 'matrix', label: 'Matrix', icon: Grid },
    { id: 'code', label: 'Code Export', icon: Code2 },
    { id: 'docs', label: 'Docs', icon: BookOpen },
    { id: 'about', label: 'About', icon: Info },
  ];

  return (
    <header className="navbar-container">
      <div className="navbar-left">
        <button 
          className="navbar-brand" 
          onClick={() => setCurrentPage('home')}
          title="Qsimulon Home"
        >
          <div className="logo-icon-wrapper">
            <Atom className="logo-icon animate-pulse" size={24} />
          </div>
          <div className="brand-text">
            <span className="brand-title">Qsimulon</span>
        
          </div>
        </button>

        <nav className="nav-links">
          {navItems.map((item) => {
            const Icon = item.icon;
            const active = currentPage === item.id;
            return (
              <button
                key={item.id}
                className={`nav-link-btn ${active ? 'active' : ''}`}
                onClick={() => setCurrentPage(item.id)}
              >
                <Icon size={16} />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>
      </div>

      <div className="navbar-right">
        {/* Preset Selector Dropdown */}
        <div className="preset-dropdown-wrapper">
          <button className="preset-dropdown-btn" title="Load Preset Quantum Circuit">
            <Layers size={15} />
            <span>Presets</span>
            <ChevronDown size={14} />
          </button>
          <div className="preset-menu glass-card">
            <div className="preset-header">Preset Quantum Circuits</div>
            {PRESET_CIRCUITS.map((p) => (
              <button
                key={p.id}
                className="preset-item"
                onClick={() => {
                  onLoadPreset(p);
                  setCurrentPage('simulator');
                }}
              >
                <div className="preset-item-title">{p.title}</div>
                <div className="preset-item-desc">{p.description}</div>
              </button>
            ))}
          </div>
        </div>

        {/* Theme Toggle */}
        {onToggleTheme && (
          <button
            className="btn-icon"
            onClick={onToggleTheme}
            title={theme === 'light' ? 'Switch to Dark Mode' : 'Switch to Light Mode'}
            aria-label="Toggle color theme"
          >
            {theme === 'light' ? <Moon size={16} /> : <Sun size={16} />}
          </button>
        )}

        {/* Backend Status Badge */}
        <div 
          className={`backend-status-badge ${isConnected ? 'connected' : isChecking ? 'checking' : 'offline'}`}
          title={
            isConnected 
              ? `Connected to Flask Backend (${backendInfo.service || 'QuantumSim API'} v${backendInfo.simulator_version || '1.0'}, Max ${backendInfo.max_qubits || 4} Qubits)`
              : 'Backend server is offline. Click refresh to test connection.'
          }
        >
          <span className={`status-dot ${isConnected ? 'online' : 'offline'}`} />
          <span className="status-text">
            {isChecking ? 'Checking...' : isConnected ? 'Backend Connected' : 'Backend Offline'}
          </span>
          <button 
            className="status-refresh-btn" 
            onClick={(e) => {
              e.stopPropagation();
              checkBackendHealth();
            }}
            disabled={isChecking}
            title="Refresh backend status"
          >
            <RefreshCw size={12} className={isChecking ? 'animate-spin' : ''} />
          </button>
        </div>
      </div>

      <style>{`
        .navbar-container {
          height: var(--header-height);
          background: var(--bg-glass-strong);
          backdrop-filter: blur(12px);
          -webkit-backdrop-filter: blur(12px);
          border-bottom: 1px solid var(--border-subtle);
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding: 0 24px;
          position: sticky;
          top: 0;
          z-index: 1000;
        }

        .navbar-left {
          display: flex;
          align-items: center;
          gap: 28px;
        }

        .navbar-brand {
          display: flex;
          align-items: center;
          gap: 12px;
          color: var(--text-primary);
        }

        .logo-icon-wrapper {
          width: 38px;
          height: 38px;
          border-radius: var(--radius-md);
          background: var(--bg-tertiary);
          border: 1px solid var(--border-medium);
          display: flex;
          align-items: center;
          justify-content: center;
          color: var(--cyan-400);
        }

        .brand-text {
          display: flex;
          align-items: center;
          gap: 6px;
        }

        .brand-title {
          font-family: var(--font-display);
          font-size: 20px;
          font-weight: 800;
          letter-spacing: -0.03em;
          color: var(--text-primary);
        }

        .brand-tag {
          font-size: 10px;
          font-weight: 700;
          padding: 2px 6px;
          background: rgba(168, 85, 247, 0.2);
          border: 1px solid rgba(168, 85, 247, 0.4);
          color: var(--purple-400);
          border-radius: 4px;
          letter-spacing: 0.05em;
        }

        .nav-links {
          display: flex;
          align-items: center;
          gap: 4px;
        }

        .nav-link-btn {
          display: flex;
          align-items: center;
          gap: 7px;
          padding: 8px 14px;
          border-radius: var(--radius-md);
          color: var(--text-secondary);
          font-size: 13.5px;
          font-weight: 500;
          transition: all var(--transition-fast);
        }

        .nav-link-btn:hover {
          color: var(--text-primary);
          background: var(--bg-tertiary);
        }

        .nav-link-btn.active {
          color: var(--cyan-500);
          background: rgba(2, 132, 199, 0.08);
          border: 1px solid var(--border-accent);
          font-weight: 600;
        }

        .navbar-right {
          display: flex;
          align-items: center;
          gap: 16px;
        }

        .preset-dropdown-wrapper {
          position: relative;
        }

        .preset-dropdown-btn {
          display: flex;
          align-items: center;
          gap: 8px;
          padding: 7px 12px;
          border-radius: var(--radius-md);
          background: rgba(255, 255, 255, 0.04);
          border: 1px solid var(--border-subtle);
          color: var(--text-secondary);
          font-size: 13px;
          font-weight: 500;
          transition: all var(--transition-fast);
        }

        .preset-dropdown-btn:hover {
          background: rgba(255, 255, 255, 0.08);
          color: var(--text-primary);
          border-color: var(--border-medium);
        }

        .preset-menu {
          position: absolute;
          top: calc(100% + 8px);
          right: 0;
          width: 280px;
          padding: 8px;
          display: none;
          flex-direction: column;
          gap: 4px;
          z-index: 1010;
        }

        .preset-dropdown-wrapper:hover .preset-menu {
          display: flex;
        }

        .preset-header {
          padding: 6px 10px;
          font-size: 11px;
          font-weight: 700;
          text-transform: uppercase;
          color: var(--text-muted);
          letter-spacing: 0.05em;
        }

        .preset-item {
          text-align: left;
          padding: 8px 10px;
          border-radius: var(--radius-sm);
          transition: all var(--transition-fast);
        }

        .preset-item:hover {
          background: rgba(0, 242, 254, 0.08);
        }

        .preset-item-title {
          font-size: 13px;
          font-weight: 600;
          color: var(--text-primary);
        }

        .preset-item-desc {
          font-size: 11px;
          color: var(--text-muted);
          margin-top: 2px;
          white-space: nowrap;
          overflow: hidden;
          text-overflow: ellipsis;
        }

        .backend-status-badge {
          display: flex;
          align-items: center;
          gap: 8px;
          padding: 6px 12px;
          border-radius: var(--radius-full);
          font-size: 12px;
          font-weight: 600;
          background: var(--bg-tertiary);
          border: 1px solid var(--border-subtle);
          transition: all var(--transition-fast);
        }

        .backend-status-badge.connected {
          border-color: rgba(74, 222, 128, 0.3);
          color: var(--green-400);
        }

        .backend-status-badge.offline {
          border-color: rgba(251, 113, 133, 0.3);
          color: var(--rose-400);
        }

        .status-refresh-btn {
          color: var(--text-muted);
          display: flex;
          align-items: center;
          justify-content: center;
          padding: 2px;
          border-radius: 4px;
          transition: color var(--transition-fast);
        }

        .status-refresh-btn:hover:not(:disabled) {
          color: var(--text-primary);
        }

        @media (max-width: 1024px) {
          .nav-links span {
            display: none;
          }
          .nav-link-btn {
            padding: 8px 10px;
          }
        }
      `}</style>
    </header>
  );
};
