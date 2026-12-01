import React, { useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import { BarChart3, RefreshCw, AlertTriangle } from 'lucide-react';
import { getAnalytics } from '../services/api';
import NeuButton from '../components/buttons/NeuButton';
import {
  ToxicDonutChart,
  ToxicVsCleanChart,
  CategoryDistributionChart,
  ActivityAreaChart,
} from '../components/charts/AnalyticsCharts';

export default function Analytics() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const load = async () => {
    setLoading(true);
    setError('');
    try {
      const res = await getAnalytics({ limit: 50, offset: 0 });
      setData(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  const total = Number(data?.total_comments ?? 0);
  const toxic = Number(data?.toxic_comments ?? 0);
  const nonToxic = Number(data?.non_toxic_comments ?? 0);
  const rate = total > 0 ? ((toxic / total) * 100).toFixed(1) : '0.0';

  return (
    <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 0.2 }}>
      <div className="page-header" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '1rem' }}>
        <div>
          <h1 className="page-title">
            <BarChart3 size={26} /> System Analytics
          </h1>
          <p className="page-subtitle">
            Aggregated toxicity distributions, category trends, and daily classification activity from the backend database.
          </p>
        </div>
        <NeuButton variant="secondary" icon={RefreshCw} loading={loading} onClick={load}>
          Refresh Data
        </NeuButton>
      </div>

      {error && (
        <div className="alert-box error" style={{ marginBottom: '1.25rem' }}>
          <AlertTriangle size={18} />
          <span>{error}</span>
        </div>
      )}

      <div className="grid-4" style={{ marginBottom: '1.25rem' }}>
        <div className="neu-card">
          <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>Total Analyzed</div>
          <div style={{ fontSize: '1.8rem', fontWeight: 800, fontFamily: 'var(--font-mono)', marginTop: '0.25rem' }}>{total}</div>
        </div>
        <div className="neu-card" style={{ borderColor: 'rgba(255,23,68,0.4)' }}>
          <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>Toxic Flagged</div>
          <div style={{ fontSize: '1.8rem', fontWeight: 800, fontFamily: 'var(--font-mono)', color: '#FF1744', marginTop: '0.25rem' }}>{toxic}</div>
        </div>
        <div className="neu-card" style={{ borderColor: 'rgba(25,217,139,0.35)' }}>
          <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>Non-Toxic</div>
          <div style={{ fontSize: '1.8rem', fontWeight: 800, fontFamily: 'var(--font-mono)', color: '#19D98B', marginTop: '0.25rem' }}>{nonToxic}</div>
        </div>
        <div className="neu-card">
          <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>Toxicity Rate</div>
          <div style={{ fontSize: '1.8rem', fontWeight: 800, fontFamily: 'var(--font-mono)', marginTop: '0.25rem' }}>{rate}%</div>
        </div>
      </div>

      <div className="grid-2" style={{ marginBottom: '1.25rem' }}>
        <div className="neu-card">
          <h3 style={{ fontSize: '0.95rem', fontWeight: 700, marginBottom: '0.75rem' }}>Toxic vs. Non-Toxic Share</h3>
          <ToxicDonutChart toxic={toxic} nonToxic={nonToxic} />
        </div>
        <div className="neu-card">
          <h3 style={{ fontSize: '0.95rem', fontWeight: 700, marginBottom: '0.75rem' }}>Toxic vs. Non-Toxic Count</h3>
          <ToxicVsCleanChart toxic={toxic} nonToxic={nonToxic} />
        </div>
      </div>

      <div className="grid-2">
        <div className="neu-card">
          <h3 style={{ fontSize: '0.95rem', fontWeight: 700, marginBottom: '0.75rem' }}>Category Distribution</h3>
          <CategoryDistributionChart distribution={data?.category_distribution || {}} />
        </div>
        <div className="neu-card">
          <h3 style={{ fontSize: '0.95rem', fontWeight: 700, marginBottom: '0.75rem' }}>Daily Activity</h3>
          <ActivityAreaChart activityByDay={data?.activity_by_day || {}} />
        </div>
      </div>
    </motion.div>
  );
}
