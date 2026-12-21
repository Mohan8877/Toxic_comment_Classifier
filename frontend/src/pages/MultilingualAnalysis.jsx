import React, { useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import { Languages, Sparkles, RotateCcw, AlertTriangle, Info, CheckCircle2 } from 'lucide-react';
import { getTranslationHealth, predictMultilingualComment } from '../services/api';
import NeuButton from '../components/buttons/NeuButton';
import ClassificationResult from '../components/results/ClassificationResult';
import { PageHeroBanner } from '../components/media/MediaShowcaseCard';

const TRAINED_INDIAN_LANGUAGES = [
  { value: 'hi', label: 'Hindi (हिन्दी)' },
  { value: 'te', label: 'Telugu (తెలుగు)' },
  { value: 'ta', label: 'Tamil (தமிழ்)' },
  { value: 'kn', label: 'Kannada (ಕನ್ನಡ)' },
  { value: 'ml', label: 'Malayalam (മലയാളം)' },
  { value: 'bn', label: 'Bengali (বাংলা)' },
  { value: 'ur', label: 'Urdu / Roman Urdu (اردو)' },
];

const TRAINED_INTERNATIONAL_LANGUAGES = [
  { value: 'en', label: 'English' },
  { value: 'es', label: 'Spanish (Español)' },
  { value: 'fr', label: 'French (Français)' },
  { value: 'de', label: 'German (Deutsch)' },
  { value: 'it', label: 'Italian (Italiano)' },
  { value: 'ru', label: 'Russian (Русский)' },
  { value: 'ja', label: 'Japanese (日本語)' },
  { value: 'zh', label: 'Chinese (中文)' },
  { value: 'ar', label: 'Arabic (العربية)' },
];

const ZEROSHOT_LANGUAGES = [
  { value: 'mr', label: 'Marathi (मराठी) — Zero-Shot' },
  { value: 'gu', label: 'Gujarati (ગુજરાતી) — Zero-Shot' },
  { value: 'pa', label: 'Punjabi (ਪੰਜਾਬੀ) — Zero-Shot' },
  { value: 'or', label: 'Odia (ଓଡ଼ିଆ) — Zero-Shot' },
  { value: 'as', label: 'Assamese (অসমীয়া) — Zero-Shot' },
  { value: 'ne', label: 'Nepali (नेपाली) — Zero-Shot' },
  { value: 'pt', label: 'Portuguese (Português) — Zero-Shot' },
  { value: 'ko', label: 'Korean (한국어) — Zero-Shot' },
  { value: 'tr', label: 'Turkish (Türkçe) — Zero-Shot' },
  { value: 'nl', label: 'Dutch (Nederlands) — Zero-Shot' },
  { value: 'pl', label: 'Polish (Polski) — Zero-Shot' },
  { value: 'vi', label: 'Vietnamese (Tiếng Việt) — Zero-Shot' },
  { value: 'th', label: 'Thai (ไทย) — Zero-Shot' },
  { value: 'id', label: 'Indonesian (Bahasa Indonesia) — Zero-Shot' },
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

  const runAnalysis = async () => {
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

  const handleAnalyze = async (e) => {
    e.preventDefault();
    await runAnalysis();
  };

  const handleReset = () => {
    setComment('');
    setLanguage('');
    setResult(null);
    setError('');
  };

  const status = providerHealth === null ? 'checking' : (providerHealth.status || 'unavailable');
  const isV3Active = Boolean(providerHealth?.v3_enabled);
  const connectionFailed = Boolean(providerHealth?.connection_failed);

  const v3StatusLabel =
    status === 'checking'
      ? 'Multilingual Model Initializing'
      : status === 'ready'
      ? 'Multilingual Model Ready'
      : connectionFailed
      ? 'Multilingual Model Connection Failed'
      : 'Multilingual Model Temporarily Unavailable';

  const v3StatusVariant = status === 'ready' ? 'success' : status === 'checking' ? 'info' : 'error';

  return (
    <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 0.2 }}>
      <PageHeroBanner
        icon={Languages}
        eyebrow={isV3Active ? 'Global Language Intelligence · XLM-RoBERTa' : 'Global Language Intelligence · TTL Pipeline'}
        title="Multilingual Comment Analysis"
        subtitle={
          isV3Active
            ? 'Analyze comments directly in multiple languages using our fine-tuned XLM-RoBERTa model.'
            : 'Translate → Tokenize → Label pipeline across 30 Indian and international languages.'
        }
        imageSrc="/media/multilingual.jpg"
      />

      {/* Multilingual Model / Translation Provider Status */}
      {isV3Active ? (
        <div
          className={`alert-box ${v3StatusVariant}`}
          style={{ marginBottom: '1.25rem' }}
        >
          {status === 'ready' ? (
            <CheckCircle2 size={18} />
          ) : status === 'checking' ? (
            <Info size={18} />
          ) : (
            <AlertTriangle size={18} />
          )}
          <div>
            <strong>{v3StatusLabel}</strong>
            <p style={{ fontSize: '0.82rem', marginTop: '0.15rem', opacity: 0.9 }}>
              {status === 'ready'
                ? 'XLM-RoBERTa · Direct multilingual classification'
                : status === 'checking'
                ? 'The multilingual model is initializing. Please try again shortly.'
                : connectionFailed
                ? 'Could not reach the backend service. Please verify the application is running.'
                : 'Multilingual analysis is temporarily unavailable. Please try again later.'}
            </p>
          </div>
        </div>
      ) : (
        <div
          className={`alert-box ${status === 'ready' ? 'success' : status === 'checking' ? 'info' : 'error'}`}
          style={{ marginBottom: '1.25rem' }}
        >
          {status === 'ready' ? <CheckCircle2 size={18} /> : <Info size={18} />}
          <div>
            <strong>
              {status === 'checking'
                ? 'Checking Multilingual Service...'
                : `TTL Translation Status: ${status.toUpperCase()}`}
            </strong>
            <p style={{ fontSize: '0.82rem', marginTop: '0.15rem', opacity: 0.9 }}>
              {status === 'checking'
                ? 'Checking backend readiness...'
                : status === 'ready'
                ? `Provider "${providerHealth.provider}" is active (${(providerHealth.supported_languages || []).length} languages configured).`
                : status === 'test_only'
                ? 'Provider is in mock/test mode. English works directly; non-English requires registered mock phrases or a live translation provider.'
                : 'Multilingual service is currently unavailable. Retrying automatically if the backend is starting.'}
            </p>
          </div>
        </div>
      )}

      <form onSubmit={handleAnalyze} className="neu-card">
        <div style={{ marginBottom: '1rem' }}>
          <label htmlFor="ttl-lang-select" style={{ display: 'block', fontSize: '0.84rem', fontWeight: 600, marginBottom: '0.5rem', color: 'var(--text-secondary)' }}>
            Comment Language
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
            <optgroup label="Trained Indian Languages" style={{ background: '#0C0C0C', color: '#A3A3A3' }}>
              {TRAINED_INDIAN_LANGUAGES.map((opt) => (
                <option key={opt.value} value={opt.value} style={{ background: '#0C0C0C', color: '#FFFFFF' }}>
                  {opt.label}
                </option>
              ))}
            </optgroup>
            <optgroup label="Trained International Languages" style={{ background: '#0C0C0C', color: '#A3A3A3' }}>
              {TRAINED_INTERNATIONAL_LANGUAGES.map((opt) => (
                <option key={opt.value} value={opt.value} style={{ background: '#0C0C0C', color: '#FFFFFF' }}>
                  {opt.label}
                </option>
              ))}
            </optgroup>
            <optgroup label="Unverified Zero-Shot Languages" style={{ background: '#0C0C0C', color: '#A3A3A3' }}>
              {ZEROSHOT_LANGUAGES.map((opt) => (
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
          placeholder="Enter a comment in any supported language..."
        />

        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: '0.65rem', flexWrap: 'wrap', gap: '0.75rem' }}>
          <span style={{ fontSize: '0.78rem', fontFamily: 'var(--font-mono)', color: comment.length > 4800 ? '#EF4444' : 'var(--text-muted)' }}>
            {comment.length.toLocaleString()} / 5,000 characters
          </span>

          <div style={{ display: 'flex', gap: '0.75rem', flexWrap: 'wrap' }}>
            <NeuButton type="button" variant="secondary" icon={RotateCcw} onClick={handleReset}>
              Clear
            </NeuButton>
            <NeuButton type="submit" variant="primary" icon={Sparkles} loading={loading} disabled={loading || !comment.trim()}>
              {loading ? 'Analyzing comment...' : 'Analyze Multilingual Comment'}
            </NeuButton>
          </div>
        </div>
      </form>

      {result?.was_truncated && (
        <div className="alert-box info" style={{ marginTop: '1rem' }}>
          <Info size={18} />
          <span>Comment exceeded the 192-token model limit and was truncated for analysis.</span>
        </div>
      )}

      {error && (
        <div className="alert-box error" style={{ marginTop: '1.25rem', justifyContent: 'space-between' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
            <AlertTriangle size={18} />
            <span>{error}</span>
          </div>
          {comment.trim() && (
            <NeuButton type="button" variant="secondary" onClick={runAnalysis}>
              Retry
            </NeuButton>
          )}
        </div>
      )}

      <ClassificationResult result={result} multilingual />
    </motion.div>
  );
}
