import React from 'react';
import { useLocation } from 'react-router-dom';
import { ChevronRight, ShieldAlert } from 'lucide-react';

const ROUTE_TITLES = {
  '/': 'Overview',
  '/single': 'Single Comment Analysis',
  '/multilingual': 'Multilingual Analysis',
  '/video': 'Video Comment Analysis',
  '/analytics': 'Analytics',
  '/history': 'Analysis History',
  '/settings': 'Settings',
};

export default function TopBar({ health }) {
  const { pathname } = useLocation();
  const title = ROUTE_TITLES[pathname] || 'Overview';
  const ready = Boolean(health?.model_loaded);

  return (
    <header className="top-bar">
      <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem', fontSize: '0.86rem' }}>
        <span style={{ color: 'var(--text-muted)', display: 'inline-flex', alignItems: 'center', gap: '0.35rem' }}>
          <ShieldAlert size={15} color="#FF1744" /> ToxiGuard
        </span>
        <ChevronRight size={14} color="var(--text-muted)" />
        <strong style={{ color: 'var(--text-primary)', fontWeight: 600 }}>{title}</strong>
      </div>

      <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
        <div
          className="status-pill neutral"
          style={{
            borderColor: ready ? 'rgba(25, 217, 139, 0.4)' : 'rgba(255, 23, 68, 0.5)',
          }}
        >
          <span className={`dot ${ready ? 'green' : 'red'}`} />
          <span>{ready ? 'DistilBERT Online' : 'Engine Offline'}</span>
        </div>
      </div>
    </header>
  );
}
