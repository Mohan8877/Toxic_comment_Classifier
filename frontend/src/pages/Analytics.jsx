import React, { useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import { BarChart3, RefreshCw, AlertTriangle } from 'lucide-react';
import { getAnalytics } from '../services/api';
import NeuButton from '../components/buttons/NeuButton';
import { PageHeroBanner } from '../components/media/MediaShowcaseCard';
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
    <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 0.22 }}>
      <PageHeroBanner
        icon={BarChart3}
        eyebrow="Telemetry & Distribution Insights"
        title="System Analytics"
        subtitle="Aggregated toxicity distributions, category trends, and daily classification activity from the backend database."
        imageSrc="/media/analytics-data.jpg"
        rightSlot={
          <NeuButton variant="secondary" icon={RefreshCw} loading={loading} onClick={load}>
            Refresh Data
          </NeuButton>
        }
      />

      {error && (
        <div className="alert-box error" style={{ marginBottom: '1.25rem' }}>
          <AlertTriangle size={18} />
          <span>{error}</span>
        </div>
      )}

      {/* Monochromatic KPI Strip with Strategic Red/Green & White Ambient Illumination */}
      <div className="analytics-kpi-grid">
        <div className="analytics-kpi-cell illuminated">
          <div className="analytics-kpi-label">Total Analyzed</div>
          <div className="analytics-kpi-value">{total.toLocaleString()}</div>
          <div className="analytics-kpi-sub">Persisted database records</div>
        </div>
        <div className="analytics-kpi-cell toxic-glow">
          <div className="analytics-kpi-label">▲ Toxic Flagged</div>
          <div className="analytics-kpi-value">{toxic.toLocaleString()}</div>
          <div className="analytics-kpi-sub">Above moderation threshold</div>
        </div>
        <div className="analytics-kpi-cell safe-glow">
          <div className="analytics-kpi-label">○ Non-Toxic</div>
          <div className="analytics-kpi-value" style={{ color: 'rgba(255,255,255,0.88)' }}>
            {nonToxic.toLocaleString()}
          </div>
          <div className="analytics-kpi-sub">Cleared benign comments</div>
        </div>
        <div className="analytics-kpi-cell illuminated">
          <div className="analytics-kpi-label">Toxicity Rate</div>
          <div className="analytics-kpi-value">{rate}%</div>
          <div className="analytics-kpi-sub">Flagged signal ratio</div>
        </div>
      </div>

      {/* Asymmetric Row 1: Proportion Donut (5) + Luminous Time-Series (7) */}
      <div className="analytics-grid-asymmetric-a">
        <div className="analytics-panel analytics-panel-illuminated">
          <div className="analytics-panel-head">
            <div>
              <div className="analytics-panel-eyebrow">01 · Proportion</div>
              <h3 className="analytics-panel-title">Toxic vs. Non-Toxic Share</h3>
              <p className="analytics-panel-desc">Monochromatic split of flagged vs. cleared volume.</p>
            </div>
            <span className="analytics-panel-tag">Share %</span>
          </div>
          <ToxicDonutChart toxic={toxic} nonToxic={nonToxic} />
        </div>

        <div className="analytics-panel analytics-panel-illuminated">
          <div className="analytics-panel-head">
            <div>
              <div className="analytics-panel-eyebrow">02 · Time-Series</div>
              <h3 className="analytics-panel-title">Daily Classification Activity</h3>
              <p className="analytics-panel-desc">Luminous trend of daily analyzed comments.</p>
            </div>
            <span className="analytics-panel-tag">Trend</span>
          </div>
          <ActivityAreaChart activityByDay={data?.activity_by_day || {}} />
        </div>
      </div>

      {/* Asymmetric Row 2: 6-Label Category Distribution (7) + Binary Volume (5) */}
      <div className="analytics-grid-asymmetric-b">
        <div className="analytics-panel">
          <div className="analytics-panel-head">
            <div>
              <div className="analytics-panel-eyebrow">03 · Multi-Label Breakdown</div>
              <h3 className="analytics-panel-title">Category Distribution</h3>
              <p className="analytics-panel-desc">Six DistilBERT toxicity dimensions with pattern differentiation.</p>
            </div>
            <span className="analytics-panel-tag">6 Labels</span>
          </div>
          <CategoryDistributionChart distribution={data?.category_distribution || {}} />
        </div>

        <div className="analytics-panel">
          <div className="analytics-panel-head">
            <div>
              <div className="analytics-panel-eyebrow">04 · Volume Comparison</div>
              <h3 className="analytics-panel-title">Toxic vs. Non-Toxic Count</h3>
              <p className="analytics-panel-desc">Direct head-to-head comment count contrast.</p>
            </div>
            <span className="analytics-panel-tag">Count</span>
          </div>
          <ToxicVsCleanChart toxic={toxic} nonToxic={nonToxic} />
        </div>
      </div>
    </motion.div>
  );
}
