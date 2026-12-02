import React, { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { motion } from 'framer-motion';
import {
  LayoutDashboard,
  MessageSquareWarning,
  Video,
  BarChart3,
  ArrowRight,
  AlertTriangle,
} from 'lucide-react';
import { getAnalytics } from '../services/api';
import { ToxicDonutChart, CategoryDistributionChart } from '../components/charts/AnalyticsCharts';
import { MediaShowcaseCard } from '../components/media/MediaShowcaseCard';
import NeuButton from '../components/buttons/NeuButton';

export default function Dashboard() {
  const navigate = useNavigate();
  const [data, setData] = useState(null);
  const [error, setError] = useState('');
  const [splitImgFailed, setSplitImgFailed] = useState(false);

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
      {/* Cinematic Workspace Hero with Muted Looping Motion Video */}
      <div className="dashboard-bento" style={{ marginBottom: '1.5rem' }}>
        <MediaShowcaseCard
          className="bento-span-12"
          variant="hero"
          imageSrc="/media/workspace-hero.jpg"
          imageAlt="Illuminated city skyline at night representing live online conversations"
          videoSrc="/media/hero-motion.webm"
          autoPlayVideo
          eyebrow="CLASSiFY · AI Moderation Workspace"
          badge={`${total.toLocaleString()} Comments Indexed`}
          title="Every Comment Signal, Visualized in Real Time"
          description="Select a moderation workflow below to classify English text, translate multilingual conversations across 30+ languages, or audit YouTube & Instagram video discussions."
        >
          <div style={{ display: 'flex', gap: '0.75rem', flexWrap: 'wrap', marginTop: '0.85rem' }}>
            <NeuButton
              variant="primary"
              icon={MessageSquareWarning}
              onClick={() => navigate('/single')}
            >
              Analyze Comment
            </NeuButton>
            <NeuButton
              variant="secondary"
              icon={Video}
              onClick={() => navigate('/video')}
            >
              Analyze Video URL
            </NeuButton>
          </div>
        </MediaShowcaseCard>

        {/* Featured 7-col Video Comment Analysis Card with Hover-Triggered Motion */}
        <MediaShowcaseCard
          className="bento-span-7"
          variant="tall"
          imageSrc="/media/youtube-creator.jpg"
          imageAlt="Broadcast studio camera capturing creator video content"
          videoSrc="/media/network-motion.webm"
          eyebrow="01 · Creator & Audience Intelligence"
          badge="YouTube · Instagram"
          title="Video Comment Analysis"
          description="Fetch live audience threads from YouTube or Instagram, score every comment across six toxicity dimensions, inspect category charts, and export PDF moderation reports."
          actionLabel={
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.4rem' }}>
              Launch Video Pipeline <ArrowRight size={14} />
            </span>
          }
          onClick={() => navigate('/video')}
        />

        {/* 5-col Single Comment Analysis Full-Bleed Card */}
        <MediaShowcaseCard
          className="bento-span-5"
          variant="tall"
          imageSrc="/media/single-comment.jpg"
          imageAlt="Close-up of smartphone screen illuminated in a dark room"
          eyebrow="02 · DistilBERT Inference"
          badge="6 Dimensions"
          title="Single Comment Analysis"
          description="Evaluate English conversations with calibrated probability scores for toxic, severe toxic, obscene, threat, insult, and identity hate."
          actionLabel={
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.4rem' }}>
              Open Analyzer <ArrowRight size={14} />
            </span>
          }
          onClick={() => navigate('/single')}
        />

        {/* 5-col Multilingual AI Analysis Card */}
        <MediaShowcaseCard
          className="bento-span-5"
          variant="wide"
          imageSrc="/media/multilingual.jpg"
          imageAlt="Earth at night showing interconnected global cities"
          eyebrow="03 · Global Language Intelligence"
          badge="30+ Languages"
          title="Multilingual AI Analysis"
          description="Auto-detect Indian and international languages, translate via the configured TTL pipeline, and compare original vs. English inference text."
          actionLabel={
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.4rem' }}>
              Translate &amp; Classify <ArrowRight size={14} />
            </span>
          }
          onClick={() => navigate('/multilingual')}
        />

        {/* 7-col Asymmetric Split Card for Analytics & Insights */}
        <div
          className="media-split-card bento-span-7"
          role="button"
          tabIndex={0}
          onClick={() => navigate('/analytics')}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') {
              e.preventDefault();
              navigate('/analytics');
            }
          }}
        >
          <div className="media-split-body">
            <div>
              <div className="media-card-meta">
                <span className="media-card-eyebrow">04 · System Intelligence</span>
                <span className="media-card-badge">{rate}% Toxicity Rate</span>
              </div>
              <h2 className="media-card-title" style={{ marginTop: '0.35rem' }}>
                Analytics &amp; Insights
              </h2>
              <p className="media-card-desc" style={{ marginTop: '0.45rem' }}>
                Explore historical toxicity ratios, multi-label category distributions, and daily classification telemetry persisted in the backend database.
              </p>
            </div>
            <div className="media-card-action">
              <BarChart3 size={14} />
              <span>Explore Telemetry</span>
              <ArrowRight size={14} />
            </div>
          </div>

          <div className="media-split-visual" aria-hidden="true">
            {!splitImgFailed && (
              <img
                src="/media/analytics-data.jpg"
                alt="Operations center displaying live analytical metrics"
                loading="lazy"
                decoding="async"
                onError={() => setSplitImgFailed(true)}
              />
            )}
          </div>
        </div>
      </div>

      {error && (
        <div className="alert-box error" style={{ marginTop: '1.25rem' }}>
          <AlertTriangle size={18} />
          <span>{error}</span>
        </div>
      )}

      <div className="section-heading" style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
        <LayoutDashboard size={15} /> Live Telemetry
      </div>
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
