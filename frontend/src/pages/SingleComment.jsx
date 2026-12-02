import React, { useState } from 'react';
import { motion } from 'framer-motion';
import { MessageSquareWarning, Sparkles, RotateCcw, AlertTriangle } from 'lucide-react';
import { predictSingleComment } from '../services/api';
import NeuButton from '../components/buttons/NeuButton';
import ClassificationResult from '../components/results/ClassificationResult';
import { PageHeroBanner } from '../components/media/MediaShowcaseCard';

export default function SingleComment() {
  const [comment, setComment] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState(null);

  const handleAnalyze = async (e) => {
    e.preventDefault();
    if (loading || !comment.trim()) return;
    setLoading(true);
    setError('');
    try {
      const res = await predictSingleComment(comment);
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
    setResult(null);
    setError('');
  };

  return (
    <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 0.2 }}>
      <PageHeroBanner
        icon={MessageSquareWarning}
        eyebrow="DistilBERT · Real-Time Inference"
        title="Single Comment Analysis"
        subtitle="Enter or paste any English comment to evaluate six toxicity dimensions using the fine-tuned DistilBERT model."
        imageSrc="/media/single-comment.jpg"
      />

      <form onSubmit={handleAnalyze} className="neu-card">
        <label htmlFor="single-comment-input" style={{ display: 'block', fontSize: '0.84rem', fontWeight: 600, marginBottom: '0.6rem', color: 'var(--text-secondary)' }}>
          Comment Input
        </label>
        <textarea
          id="single-comment-input"
          className="neu-inset neu-textarea"
          value={comment}
          onChange={(e) => setComment(e.target.value)}
          maxLength={5000}
          placeholder="Paste or type a comment to analyze (e.g., 'Thank you for sharing this helpful guide!' or a toxic comment)..."
        />
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: '0.65rem', flexWrap: 'wrap', gap: '0.75rem' }}>
          <span style={{ fontSize: '0.78rem', fontFamily: 'var(--font-mono)', color: comment.length > 4800 ? '#ef4444' : 'var(--text-muted)' }}>
            {comment.length.toLocaleString()} / 5,000 characters
          </span>

          <div style={{ display: 'flex', gap: '0.75rem', flexWrap: 'wrap' }}>
            <NeuButton type="button" variant="secondary" icon={RotateCcw} onClick={handleReset} disabled={loading && !comment}>
              Clear
            </NeuButton>
            <NeuButton type="submit" variant="primary" icon={Sparkles} loading={loading} disabled={!comment.trim()}>
              Analyze Comment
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

      <ClassificationResult result={result} />
    </motion.div>
  );
}
