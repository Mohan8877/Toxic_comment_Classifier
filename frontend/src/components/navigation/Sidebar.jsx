import React from 'react';
import { NavLink } from 'react-router-dom';
import {
  LayoutDashboard,
  MessageSquareWarning,
  Languages,
  Video,
  BarChart3,
  History,
  Settings,
  X,
} from 'lucide-react';
import ClassifyWordmark from '../common/ClassifyWordmark';

const NAV_ITEMS = [
  { to: '/', label: 'Overview', icon: LayoutDashboard },
  { to: '/single', label: 'Single Comment Analysis', icon: MessageSquareWarning },
  { to: '/multilingual', label: 'Multilingual Analysis', icon: Languages },
  { to: '/video', label: 'Video Analysis', icon: Video },
  { to: '/analytics', label: 'Analytics', icon: BarChart3 },
  { to: '/history', label: 'History', icon: History },
  { to: '/settings', label: 'Settings', icon: Settings },
];

export default function Sidebar({ health, open, onClose, onBackToHome }) {
  const ready = Boolean(health?.model_loaded);

  return (
    <aside className={`sidebar ${open ? 'open' : ''}`} aria-label="Workspace navigation">
      <div>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', padding: '0.25rem 0.4rem' }}>
          <button
            type="button"
            onClick={onBackToHome}
            style={{ background: 'none', border: 'none', cursor: 'pointer', padding: 0 }}
            title="Return to landing screen"
          >
            <ClassifyWordmark size="1.35rem" />
          </button>

          {open && (
            <button
              type="button"
              className="neu-btn neu-btn-secondary"
              style={{ padding: '0.35rem' }}
              onClick={onClose}
              aria-label="Close navigation menu"
            >
              <X size={16} />
            </button>
          )}
        </div>

        <nav className="nav-list">
          {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              end={to === '/'}
              onClick={onClose}
              className={({ isActive }) => `nav-item ${isActive ? 'active' : ''}`}
            >
              <Icon size={17} />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>
      </div>

      <div className="sidebar-status">
        <span>Inference Engine</span>
        <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.4rem', color: 'var(--text-secondary)' }}>
          <span className={`dot ${ready ? 'green' : 'red'}`} />
          {ready ? 'Online' : 'Offline'}
        </span>
      </div>
    </aside>
  );
}
