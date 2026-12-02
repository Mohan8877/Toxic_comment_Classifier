import React, { useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import { Settings as SettingsIcon, Cpu, Globe, Video, RefreshCw } from 'lucide-react';
import { getHealth, getTranslationHealth } from '../services/api';
import NeuButton from '../components/buttons/NeuButton';

export default function Settings() {
  const [health, setHealth] = useState(null);
  const [translationHealth, setTranslationHealth] = useState(null);
  const [loading, setLoading] = useState(true);

  const checkAll = async () => {
    setLoading(true);
    const [h, th] = await Promise.all([getHealth(), getTranslationHealth()]);
    setHealth(h);
    setTranslationHealth(th);
    setLoading(false);
  };

  useEffect(() => {
    checkAll();
  }, []);

  return (
    <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 0.2 }}>
      <div className="page-header" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '1rem' }}>
        <div>
          <h1 className="page-title">
            <SettingsIcon size={26} /> System Settings &amp; Diagnostics
          </h1>
          <p className="page-subtitle">
            Live backend readiness, model configuration, and API credential setup reference.
          </p>
        </div>
        <NeuButton variant="secondary" icon={RefreshCw} loading={loading} onClick={checkAll}>
          Re-check Status
        </NeuButton>
      </div>

      <div className="grid-3" style={{ marginBottom: '1.25rem' }}>
        <div className="neu-card">
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.65rem' }}>
            <Cpu size={18} color="#FFFFFF" />
            <strong>DistilBERT Inference</strong>
          </div>
          <span className={`status-pill ${health?.model_loaded ? 'clean' : 'toxic'}`}>
            {health?.model_loaded ? 'MODEL READY' : 'UNAVAILABLE'}
          </span>
          <p style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', marginTop: '0.6rem' }}>
            Checkpoint: <code>exp_v1_tuned</code> · 6 sigmoid labels · Threshold: 0.50
          </p>
        </div>

        <div className="neu-card">
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.65rem' }}>
            <Globe size={18} color="#3B82F6" />
            <strong>TTL Translation</strong>
          </div>
          <span className={`status-pill ${translationHealth?.status === 'ready' ? 'clean' : 'neutral'}`}>
            {String(translationHealth?.status || 'unavailable').toUpperCase()}
          </span>
          <p style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', marginTop: '0.6rem' }}>
            Provider: <code>{translationHealth?.provider || 'none'}</code>
          </p>
        </div>

        <div className="neu-card">
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.65rem' }}>
            <Video size={18} color="#FFFFFF" />
            <strong>Social Media APIs</strong>
          </div>
          <span className="status-pill neutral">MODULAR ADAPTERS</span>
          <p style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', marginTop: '0.6rem' }}>
            YouTube Data API v3 via <code>YOUTUBE_API_KEY</code> · Instagram requires Meta App Review
          </p>
        </div>
      </div>

      <div className="neu-card">
        <h3 style={{ fontSize: '1rem', fontWeight: 700, marginBottom: '0.75rem' }}>
          Backend Environment Configuration (.env)
        </h3>
        <pre
          className="neu-inset"
          style={{
            padding: '1rem 1.2rem',
            fontFamily: 'var(--font-mono)',
            fontSize: '0.8rem',
            color: 'var(--text-secondary)',
            overflowX: 'auto',
          }}
        >
{`# Core API & Model
DATABASE_URL=sqlite:///./toxicity.db
MODEL_PATH=models/distilbert_experiments/exp_v1_tuned
TOKENIZER_PATH=models/distilbert_experiments/exp_v1_tuned

# Multilingual TTL Translation
TRANSLATION_PROVIDER=libretranslate   # none | mock | libretranslate | google
TRANSLATION_API_URL=http://localhost:5000
TRANSLATION_API_KEY=

# YouTube Video Comment Analysis
YOUTUBE_API_KEY=your_youtube_data_api_v3_key`}
        </pre>
      </div>
    </motion.div>
  );
}
