import React, { useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import { Languages, Sparkles, RotateCcw, AlertTriangle, Info, CheckCircle2 } from 'lucide-react';
import { getTranslationHealth, predictMultilingualComment } from '../services/api';
import NeuButton from '../components/buttons/NeuButton';
import ClassificationResult from '../components/results/ClassificationResult';
import { PageHeroBanner } from '../components/media/MediaShowcaseCard';

const INDIAN_LANGUAGES = [
  { value: 'hi', label: 'Hindi (hi)' },
  { value: 'te', label: 'Telugu (te)' },
  { value: 'ta', label: 'Tamil (ta)' },
  { value: 'kn', label: 'Kannada (kn)' },
  { value: 'ml', label: 'Malayalam (ml)' },
  { value: 'bn', label: 'Bengali (bn)' },
  { value: 'mr', label: 'Marathi (mr)' },
  { value: 'gu', label: 'Gujarati (gu)' },
  { value: 'pa', label: 'Punjabi (pa)' },
  { value: 'or', label: 'Odia (or)' },
  { value: 'ur', label: 'Urdu (ur)' },
  { value: 'as', label: 'Assamese (as)' },
  { value: 'ne', label: 'Nepali (ne)' },
];

const INTERNATIONAL_LANGUAGES = [
  { value: 'en', label: 'English (en)' },
  { value: 'es', label: 'Spanish (es)' },
  { value: 'fr', label: 'French (fr)' },
  { value: 'de', label: 'German (de)' },
  { value: 'it', label: 'Italian (it)' },
  { value: 'pt', label: 'Portuguese (pt)' },
  { value: 'ru', label: 'Russian (ru)' },
  { value: 'ja', label: 'Japanese (ja)' },
  { value: 'ko', label: 'Korean (ko)' },
  { value: 'zh', label: 'Chinese (zh)' },
  { value: 'ar', label: 'Arabic (ar)' },
  { value: 'tr', label: 'Turkish (tr)' },
  { value: 'nl', label: 'Dutch (nl)' },
  { value: 'pl', label: 'Polish (pl)' },
  { value: 'vi', label: 'Vietnamese (vi)' },
  { value: 'th', label: 'Thai (th)' },
  { value: 'id', label: 'Indonesian (id)' },
];

export default function MultilingualAnalysis() {
  const [comment, setComment] = useState('');
  const [language, setLanguage] = useState('');
  const [providerHealth, setProviderHealth] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState(null);

  useEffect(() => {
    let cancelled = false;
    let timer = null;
    let retriesLeft = 3;

    const check = async () => {
      const h = await getTranslationHealth();
      if (cancelled) return;
      setProviderHealth(h);
      if (h?.status === 'unavailable' && retriesLeft > 0) {
        retriesLeft -= 1;
        timer = setTimeout(check, 4000);
      }
    };

    check();
    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
    };
  }, []);

  const handleAnalyze = async (e) => {
    e.preventDefault();
    if (loading || !comment.trim()) return;
    setLoading(true);
    setError('');
    try {
      const res = await predictMultilingualComment(comment, language || null);
      setResult(res);
    } catch (err) {
      setResult(null);
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleReset = () => {
    setComment('');
    setLanguage('');
    setResult(null);
    setError('');
  };

  const status = providerHealth === null ? 'checking' : (providerHealth.status || 'unavailable');

  return (
    <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 0.2 }}>
      <PageHeroBanner
        icon={Languages}
        eyebrow="Global Language Intelligence · TTL Pipeline"
        title="Multilingual TTL Analysis"
        subtitle="Translate → Tokenize → Label pipeline across 30 Indian and international languages."
        imageSrc="/media/multilingual.jpg"
      />

      {/* Translation Provider Status */}
      <div
        className={`alert-box ${status === 'ready' ? 'success' : 'info'}`}
        style={{ marginBottom: '1.25rem' }}
      >
        {status === 'ready' ? <CheckCircle2 size={18} /> : <Info size={18} />}
        <div>
          <strong>TTL Translation Status: {status.toUpperCase()}</strong>
          <p style={{ fontSize: '0.82rem', marginTop: '0.15rem', opacity: 0.9 }}>
            {status === 'checking'
              ? 'Checking backend translation provider readiness...'
              : status === 'ready'
              ? `Provider "${providerHealth.provider}" is active (${(providerHealth.supported_languages || []).length} languages configured).`
              : status === 'test_only'
              ? 'Provider is in mock/test mode. English works directly; non-English requires registered mock phrases or a live translation provider.'
              : 'Translation provider is currently unavailable or not configured. English comments run directly; retrying automatically if the backend is starting.'}
          </p>
        </div>
      </div>

      <form onSubmit={handleAnalyze} className="neu-card">
        <div style={{ marginBottom: '1rem' }}>
          <label htmlFor="ttl-lang-select" style={{ display: 'block', fontSize: '0.84rem', fontWeight: 600, marginBottom: '0.5rem', color: 'var(--text-secondary)' }}>
            Source Language
          </label>
          <select
            id="ttl-lang-select"
            className="neu-inset neu-select"
            value={language}
            onChange={(e) => setLanguage(e.target.value)}
          >
            <option value="" style={{ background: '#0C0C0C', color: '#FFFFFF' }}>
              Automatic Detection
            </option>
            <optgroup label="Indian Languages" style={{ background: '#0C0C0C', color: '#A3A3A3' }}>
              {INDIAN_LANGUAGES.map((opt) => (
                <option key={opt.value} value={opt.value} style={{ background: '#0C0C0C', color: '#FFFFFF' }}>
                  {opt.label}
                </option>
              ))}
            </optgroup>
            <optgroup label="International Languages" style={{ background: '#0C0C0C', color: '#A3A3A3' }}>
              {INTERNATIONAL_LANGUAGES.map((opt) => (
                <option key={opt.value} value={opt.value} style={{ background: '#0C0C0C', color: '#FFFFFF' }}>
                  {opt.label}
                </option>
              ))}
            </optgroup>
          </select>
        </div>

        <label htmlFor="ttl-comment-input" style={{ display: 'block', fontSize: '0.84rem', fontWeight: 600, marginBottom: '0.5rem', color: 'var(--text-secondary)' }}>
          Multilingual Comment Input
        </label>
        <textarea
          id="ttl-comment-input"
          className="neu-inset neu-textarea"
          value={comment}
          onChange={(e) => setComment(e.target.value)}
          maxLength={5000}
          placeholder="Paste a comment in any Indian or international language..."
        />

        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: '0.65rem', flexWrap: 'wrap', gap: '0.75rem' }}>
          <span style={{ fontSize: '0.78rem', fontFamily: 'var(--font-mono)', color: comment.length > 4800 ? '#EF4444' : 'var(--text-muted)' }}>
            {comment.length.toLocaleString()} / 5,000 characters
          </span>

          <div style={{ display: 'flex', gap: '0.75rem', flexWrap: 'wrap' }}>
            <NeuButton type="button" variant="secondary" icon={RotateCcw} onClick={handleReset}>
              Clear
            </NeuButton>
            <NeuButton type="submit" variant="primary" icon={Sparkles} loading={loading} disabled={!comment.trim()}>
              Analyze Multilingual Comment
            </NeuButton>
          </div>
        </div>
      </form>

      {error && (
        <div className="alert-box error" style={{ marginTop: '1.25rem' }}>
          <AlertTriangle size={18} />
          <span>{error}</span>
        </div>
      )}

      <ClassificationResult result={result} multilingual />
    </motion.div>
  );
}
