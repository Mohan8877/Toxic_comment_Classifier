import React, { useState } from 'react';
import { motion } from 'framer-motion';
import {
  ShieldAlert,
  ShieldCheck,
  AlertCircle,
  Globe,
  CheckCircle2,
  AlertTriangle,
  ChevronDown,
  ChevronUp,
} from 'lucide-react';
import { LABELS } from '../../services/api';
import CircularGauge from './CircularGauge';

const CATEGORY_COLORS = {
  toxic: '#EF4444',
  severe_toxic: '#B91C1C',
  obscene: '#EC4899',
  threat: '#F97316',
  insult: '#F59E0B',
  identity_hate: '#A855F7',
};

function formatLabel(label) {
  return label.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());
}

/**
 * Derive visual presentation state from the backend's authoritative
 * `moderation_action` (allow <0.30, flag 0.30–0.74, hide_and_flag >=0.75)
 * and `is_toxic` classification without altering model scoring logic.
 */
function getAdaptiveTheme(result) {
  const action = result?.moderation_action;
  const isToxic = Boolean(result?.is_toxic);
  const hasExplicitPolicy = Boolean(result?.decision_policy);

  if (action === 'flag' || (hasExplicitPolicy && !isToxic && action === 'hide_and_flag')) {
    return {
      panelClass: 'caution',
      pillClass: 'caution',
      accent: '#F97316',
      bgIcon: 'rgba(249, 115, 22, 0.14)',
      borderIcon: 'rgba(249, 115, 22, 0.5)',
      Icon: AlertCircle,
      heading: isToxic ? 'MODERATE TOXICITY — CAUTION' : 'CAUTION — BORDERLINE SIGNAL',
      badgeText: isToxic ? 'TOXIC · CAUTION' : 'CAUTION',
    };
  }

  if (isToxic || (!hasExplicitPolicy && action === 'hide_and_flag')) {
    return {
      panelClass: 'toxic',
      pillClass: 'toxic',
      accent: '#EF4444',
      bgIcon: 'rgba(239, 68, 68, 0.14)',
      borderIcon: 'rgba(239, 68, 68, 0.5)',
      Icon: ShieldAlert,
      heading: 'TOXIC CONTENT DETECTED',
      badgeText: 'TOXIC',
    };
  }

  return {
    panelClass: 'clean',
    pillClass: 'clean',
    accent: '#22C55E',
    bgIcon: 'rgba(34, 197, 94, 0.14)',
    borderIcon: 'rgba(34, 197, 94, 0.5)',
    Icon: ShieldCheck,
    heading: 'NON-TOXIC COMMENT',
    badgeText: 'SAFE · NON-TOXIC',
  };
}

export default function ClassificationResult({ result, multilingual = false }) {
  const [expanded, setExpanded] = useState(false);

  if (!result) return null;

  const isToxic = Boolean(result.is_toxic);
  const score = Number(result.toxicity_score ?? 0);
  const categories = result.categories || {};
  const action = formatLabel(result.moderation_action || 'unknown');
  const flaggedLabels = Array.isArray(result.activated_labels)
    ? result.activated_labels
    : LABELS.filter((l) => Number(categories[l] ?? 0) >= Number(result.thresholds?.[l] ?? 0.5));
  const theme = getAdaptiveTheme(result);
  const VerdictIcon = theme.Icon;

  return (
    <motion.div
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.28 }}
      style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem', marginTop: '1.5rem' }}
    >
      {/* Toxicity-Adaptive Verdict Panel */}
      <div className={`verdict-panel ${theme.panelClass}`}>
        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            flexWrap: 'wrap',
            gap: '1.25rem',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: '1rem', flex: 1, minWidth: 260 }}>
            <div
              style={{
                width: 48,
                height: 48,
                borderRadius: 12,
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                background: theme.bgIcon,
                border: `1px solid ${theme.borderIcon}`,
                color: theme.accent,
                flexShrink: 0,
              }}
            >
              <VerdictIcon size={24} />
            </div>

            <div>
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem', flexWrap: 'wrap' }}>
                <span
                  style={{
                    fontSize: '1.18rem',
                    fontWeight: 800,
                    color: theme.accent,
                    letterSpacing: '0.01em',
                  }}
                >
                  {theme.heading}
                </span>
                <span className={`status-pill ${theme.pillClass}`}>
                  {theme.badgeText}
                </span>
              </div>

              <p style={{ fontSize: '0.86rem', color: 'var(--text-secondary)', marginTop: '0.28rem' }}>
                {flaggedLabels.length > 0
                  ? `Detected categories: ${flaggedLabels.map(formatLabel).join(', ')}.`
                  : theme.panelClass === 'caution'
                  ? 'Toxicity score falls in the moderate caution band (0.30–0.74) below the 0.50 category flag cutoff.'
                  : 'All six toxicity categories scored within the safe range.'}
              </p>
            </div>
          </div>

          <CircularGauge score={score} isToxic={isToxic} accentColor={theme.accent} />
        </div>
      </div>

      {/* Metadata Metrics */}
      <div className="grid-3">
        <div className="neu-card" style={{ padding: '1rem 1.25rem' }}>
          <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>
            Peak Probability
          </div>
          <div style={{ fontSize: '1.35rem', fontWeight: 700, fontFamily: 'var(--font-mono)', color: theme.accent, marginTop: '0.25rem' }}>
            {score.toFixed(4)}
          </div>
          <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', marginTop: '0.2rem' }}>
            0.00–0.29 Safe · 0.30–0.74 Caution · ≥0.75 High
          </div>
        </div>
        <div className="neu-card" style={{ padding: '1rem 1.25rem' }}>
          <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>
            Recommended Action
          </div>
          <div style={{ fontSize: '1.2rem', fontWeight: 700, marginTop: '0.28rem' }}>{action}</div>
        </div>
        <div className="neu-card" style={{ padding: '1rem 1.25rem' }}>
          <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>
            Persistence
          </div>
          <div style={{ fontSize: '1rem', fontWeight: 600, marginTop: '0.35rem', display: 'flex', alignItems: 'center', gap: '0.45rem' }}>
            {result.persistence_status === 'saved' ? (
              <>
                <CheckCircle2 size={16} color="#22C55E" /> Saved to History
              </>
            ) : (
              <>
                <AlertTriangle size={16} color="#EF4444" /> Not Saved
              </>
            )}
          </div>
        </div>
      </div>

      {/* Multilingual Comparison */}
      {multilingual && (
        <div className="neu-card">
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.9rem' }}>
            <Globe size={17} color="#3B82F6" />
            <strong style={{ fontSize: '0.95rem' }}>
              {result.translation_performed || result.translated_comment
                ? 'TTL Language & Translation Details'
                : 'Multilingual Model & Language Details'}
            </strong>
          </div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.6rem', marginBottom: '1rem' }}>
            <span className="status-pill info">
              Detected: {result.detected_language} ({result.detected_language_code})
            </span>
            {result.selected_language && (
              <span className="status-pill neutral">
                Selected: {result.selected_language}
              </span>
            )}
            <span className="status-pill neutral">
              {result.translation_performed || result.translated_comment
                ? `Translation: ${formatLabel(result.translation_status)}`
                : 'Direct Native Inference'}
            </span>
            <span className="status-pill neutral">
              {result.translation_performed || result.translated_comment
                ? `Provider: ${result.translation_provider}`
                : `Model: XLM-RoBERTa (${result.model_version || 'classify_v3_xlmr'})`}
            </span>
            {typeof result.latency_ms === 'number' && Number.isFinite(result.latency_ms) && (
              <span className="status-pill neutral">
                Processing Time: {result.latency_ms.toFixed(1)} ms
              </span>
            )}
          </div>
          {!isToxic && flaggedLabels.length > 0 && result.decision_policy && (
            <p style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', marginBottom: '0.85rem' }}>
              Note: Category thresholds ({flaggedLabels.map(formatLabel).join(', ')}) were exceeded while the overall {result.decision_policy} decision remained non-toxic.
            </p>
          )}
          <div className={result.translated_comment ? 'grid-2' : undefined}>
            <div className="neu-inset" style={{ padding: '0.95rem 1.1rem' }}>
              <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', textTransform: 'uppercase', marginBottom: '0.35rem' }}>
                Original Comment
              </div>
              <p style={{ fontSize: '0.9rem', wordBreak: 'break-word' }}>{result.original_comment}</p>
            </div>
            {result.translated_comment && (
              <div className="neu-inset" style={{ padding: '0.95rem 1.1rem' }}>
                <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', textTransform: 'uppercase', marginBottom: '0.35rem' }}>
                  Translated English Input
                </div>
                <p style={{ fontSize: '0.9rem', wordBreak: 'break-word' }}>{result.translated_comment}</p>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Six-Label Breakdown */}
      <div className="neu-card">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.85rem' }}>
          <span style={{ fontSize: '0.92rem', fontWeight: 700 }}>
            Six-Label Probability Breakdown
          </span>
          <button
            type="button"
            className="neu-btn neu-btn-secondary"
            style={{ padding: '0.35rem 0.75rem', fontSize: '0.76rem' }}
            onClick={() => setExpanded((v) => !v)}
          >
            {expanded ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
            <span>{expanded ? 'Hide Details' : 'Prediction Details'}</span>
          </button>
        </div>

        {LABELS.map((label) => {
          const val = Number(categories[label] ?? 0);
          const pct = `${(val * 100).toFixed(1)}%`;
          const threshold = Number(result.thresholds?.[label] ?? 0.5);
          const flagged = Array.isArray(result.activated_labels)
            ? result.activated_labels.includes(label)
            : val >= threshold;
          const barColor = flagged ? CATEGORY_COLORS[label] || '#EF4444' : '#22C55E';
          return (
            <div className="cat-row" key={label}>
              <span style={{ fontSize: '0.85rem', fontWeight: 500, color: flagged ? '#FFFFFF' : 'var(--text-secondary)', display: 'inline-flex', alignItems: 'center', gap: '0.45rem' }}>
                <span style={{ width: 8, height: 8, borderRadius: '50%', background: CATEGORY_COLORS[label] || '#858585', flexShrink: 0 }} />
                {formatLabel(label)}
              </span>
              <div className="cat-track">
                <div className="cat-fill" style={{ width: pct, background: barColor }} />
              </div>
              <span style={{ fontFamily: 'var(--font-mono)', fontSize: '0.8rem', textAlign: 'right' }}>
                {pct}
              </span>
              <span className={`status-pill ${flagged ? 'toxic' : 'clean'}`} style={{ justifyContent: 'center' }}>
                {flagged ? 'FLAG' : 'CLEAR'}
              </span>
            </div>
          );
        })}

        {expanded && (
          <div className="neu-inset" style={{ marginTop: '1rem', padding: '0.9rem 1rem', fontSize: '0.8rem', color: 'var(--text-secondary)', fontFamily: 'var(--font-mono)' }}>
            <div>Model Version: {result.model_version || 'distilbert_tuned_experimental'}</div>
            <div>Classified At: {result.classified_at || 'N/A'}</div>
            {result.decision_policy && <div>Decision Policy: {result.decision_policy}</div>}
            <div>
              Decision Threshold:{' '}
              {result.thresholds
                ? LABELS.map((l) => `${l}=${Number(result.thresholds[l]).toFixed(2)}`).join(', ')
                : '0.5000 per label (sigmoid)'}
            </div>
          </div>
        )}
      </div>
    </motion.div>
  );
}
