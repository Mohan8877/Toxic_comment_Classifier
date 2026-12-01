import React, { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { motion } from 'framer-motion';
import {
  LayoutDashboard,
  MessageSquareWarning,
  Languages,
  Video,
  ArrowRight,
  AlertTriangle,
} from 'lucide-react';
import { getAnalytics } from '../services/api';
import { ToxicDonutChart, CategoryDistributionChart } from '../components/charts/AnalyticsCharts';

export default function Dashboard() {
  const navigate = useNavigate();
  const [data, setData] = useState(null);
  const [error, setError] = useState('');

  useEffect(() => {
    getAnalytics({ limit: 6, offset: 0 })
      .then(setData)
      .catch((err) => setError(err.message));
  }, []);

  const total = Number(data?.total_comments ?? 0);
  const toxic = Number(data?.toxic_comments ?? 0);
  const nonToxic = Number(data?.non_toxic_comments ?? 0);
  const rate = total > 0 ? ((toxic / total) * 100).toFixed(1) : '0.0';

  return (
    <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 0.25 }}>
      <div className="page-header">
        <h1 className="page-title">
          <LayoutDashboard size={24} /> Workspace Overview
        </h1>
        <p className="page-subtitle">
          Select an analysis workflow or inspect live classification metrics from the backend.
        </p>
      </div>

      <div className="grid-3">
        <div
          className="neu-card neu-card-interactive"
          style={{ cursor: 'pointer', display: 'flex', flexDirection: 'column', justifyContent: 'space-between' }}
          onClick={() => navigate('/single')}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => e.key === 'Enter' && navigate('/single')}
        >
          <div>
            <MessageSquareWarning size={20} color="#FFFFFF" />
            <h2 style={{ marginTop: '0.9rem', fontSize: '1.05rem', fontWeight: 700 }}>
              Single Comment Analysis
            </h2>
            <p style={{ color: 'var(--text-secondary)', fontSize: '0.85rem', marginTop: '0.35rem' }}>
              Classify English text across six toxicity dimensions with real model probabilities.
            </p>
          </div>
          <div style={{ marginTop: '1.1rem', display: 'inline-flex', alignItems: 'center', gap: '0.35rem', fontSize: '0.82rem', fontWeight: 600 }}>
            Open <ArrowRight size={14} />
          </div>
        </div>

        <div
          className="neu-card neu-card-interactive"
          style={{ cursor: 'pointer', display: 'flex', flexDirection: 'column', justifyContent: 'space-between' }}
          onClick={() => navigate('/multilingual')}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => e.key === 'Enter' && navigate('/multilingual')}
        >
          <div>
            <Languages size={20} color="#FFFFFF" />
            <h2 style={{ marginTop: '0.9rem', fontSize: '1.05rem', fontWeight: 700 }}>
              Multilingual Analysis
            </h2>
            <p style={{ color: 'var(--text-secondary)', fontSize: '0.85rem', marginTop: '0.35rem' }}>
              Detect language, translate via TTL, and compare original vs. English inference text.
            </p>
          </div>
          <div style={{ marginTop: '1.1rem', display: 'inline-flex', alignItems: 'center', gap: '0.35rem', fontSize: '0.82rem', fontWeight: 600 }}>
            Open <ArrowRight size={14} />
          </div>
        </div>

        <div
          className="neu-card neu-card-interactive"
          style={{ cursor: 'pointer', display: 'flex', flexDirection: 'column', justifyContent: 'space-between' }}
          onClick={() => navigate('/video')}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => e.key === 'Enter' && navigate('/video')}
        >
          <div>
            <Video size={20} color="#FFFFFF" />
            <h2 style={{ marginTop: '0.9rem', fontSize: '1.05rem', fontWeight: 700 }}>
              Video Comment Analysis
            </h2>
            <p style={{ color: 'var(--text-secondary)', fontSize: '0.85rem', marginTop: '0.35rem' }}>
              Analyze YouTube and Instagram video comments with charts and exportable reports.
            </p>
          </div>
          <div style={{ marginTop: '1.1rem', display: 'inline-flex', alignItems: 'center', gap: '0.35rem', fontSize: '0.82rem', fontWeight: 600 }}>
            Open <ArrowRight size={14} />
          </div>
        </div>
      </div>

      {error && (
        <div className="alert-box error" style={{ marginTop: '1.5rem' }}>
          <AlertTriangle size={18} />
          <span>{error}</span>
        </div>
      )}

      <div className="section-heading">Live Telemetry</div>
      <div className="grid-4" style={{ marginBottom: '1.25rem' }}>
        <div className="neu-card">
          <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>Total Analyzed</div>
          <div style={{ fontSize: '1.65rem', fontWeight: 700, fontFamily: 'var(--font-mono)', marginTop: '0.25rem' }}>{total}</div>
        </div>
        <div className="neu-card">
          <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>Toxic</div>
          <div style={{ fontSize: '1.65rem', fontWeight: 700, fontFamily: 'var(--font-mono)', color: '#EF4444', marginTop: '0.25rem' }}>{toxic}</div>
        </div>
        <div className="neu-card">
          <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>Non-Toxic</div>
          <div style={{ fontSize: '1.65rem', fontWeight: 700, fontFamily: 'var(--font-mono)', color: '#22C55E', marginTop: '0.25rem' }}>{nonToxic}</div>
        </div>
        <div className="neu-card">
          <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>Toxicity Rate</div>
          <div style={{ fontSize: '1.65rem', fontWeight: 700, fontFamily: 'var(--font-mono)', marginTop: '0.25rem' }}>{rate}%</div>
        </div>
      </div>

      <div className="grid-2">
        <div className="neu-card">
          <h3 style={{ fontSize: '0.92rem', fontWeight: 600, marginBottom: '0.5rem' }}>Toxic vs. Non-Toxic Share</h3>
          <ToxicDonutChart toxic={toxic} nonToxic={nonToxic} />
        </div>
        <div className="neu-card">
          <h3 style={{ fontSize: '0.92rem', fontWeight: 600, marginBottom: '0.5rem' }}>Category Distribution</h3>
          <CategoryDistributionChart distribution={data?.category_distribution || {}} />
        </div>
      </div>
    </motion.div>
  );
}
