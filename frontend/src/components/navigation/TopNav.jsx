import React, { useState } from 'react';
import { NavLink } from 'react-router-dom';
import {
  Home,
  MessageSquareWarning,
  Languages,
  Video,
  BarChart3,
  History,
  Settings,
  ShieldAlert,
  Menu,
  X,
} from 'lucide-react';

const NAV_ITEMS = [
  { to: '/', label: 'Home', icon: Home },
  { to: '/single', label: 'Single Comment', icon: MessageSquareWarning },
  { to: '/multilingual', label: 'Multilingual', icon: Languages },
  { to: '/video', label: 'Video Analysis', icon: Video },
  { to: '/analytics', label: 'Analytics', icon: BarChart3 },
  { to: '/history', label: 'History', icon: History },
  { to: '/settings', label: 'Settings', icon: Settings },
];

export default function TopNav({ health }) {
  const [mobileOpen, setMobileOpen] = useState(false);
  const ready = Boolean(health?.model_loaded);

  return (
    <header className="top-nav">
      <div className="top-nav-inner">
        <NavLink to="/" className="brand-link" onClick={() => setMobileOpen(false)}>
          <div className="brand-icon-wrap">
            <ShieldAlert size={20} />
          </div>
          <div>
            <div className="brand-title">ToxiGuard</div>
            <div className="brand-sub">AI Moderation Service</div>
          </div>
        </NavLink>

        <nav className="top-nav-links" aria-label="Primary navigation">
          {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              end={to === '/'}
              className={({ isActive }) => `top-nav-item ${isActive ? 'active' : ''}`}
            >
              <Icon size={15} />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>

        <div className="top-nav-actions">
          <div
            className="status-pill neutral"
            title={ready ? 'FastAPI & DistilBERT Online' : 'Backend Unavailable'}
          >
            <span className={`dot ${ready ? 'green' : 'red'}`} />
            <span>{ready ? 'AI Online' : 'Offline'}</span>
          </div>

          <button
            type="button"
            className="neu-btn neu-btn-secondary mobile-menu-btn"
            style={{ padding: '0.45rem 0.65rem' }}
            onClick={() => setMobileOpen((v) => !v)}
            aria-label="Toggle navigation menu"
          >
            {mobileOpen ? <X size={18} /> : <Menu size={18} />}
          </button>
        </div>
      </div>

      {mobileOpen && (
        <nav className="mobile-drawer" aria-label="Mobile navigation">
          {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              end={to === '/'}
              onClick={() => setMobileOpen(false)}
              className={({ isActive }) => `top-nav-item ${isActive ? 'active' : ''}`}
            >
              <Icon size={16} />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>
      )}
    </header>
  );
}
