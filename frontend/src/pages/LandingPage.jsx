import React from 'react';
import { motion } from 'framer-motion';
import { ArrowRight, ShieldCheck, Languages, Video, BarChart3 } from 'lucide-react';
import ClassifyWordmark from '../components/common/ClassifyWordmark';
import NeuButton from '../components/buttons/NeuButton';

const HIGHLIGHTS = [
  { icon: ShieldCheck, label: 'Intelligent Toxicity Detection' },
  { icon: Languages, label: 'Multilingual Comment Understanding' },
  { icon: Video, label: 'YouTube & Instagram Comment Analysis' },
  { icon: BarChart3, label: 'AI-Powered Content Insights' },
];

export default function LandingPage({ onGetStarted, transitioning }) {
  return (
    <main className="landing-screen">
      <div className="landing-atmosphere" aria-hidden="true" />

      <motion.div
        className="landing-content"
        style={{ position: 'relative', zIndex: 2 }}
        initial={{ opacity: 0, y: 18 }}
        animate={{ opacity: transitioning ? 0 : 1, y: transitioning ? -12 : 0 }}
        transition={{ duration: 0.55, ease: [0.22, 1, 0.36, 1] }}
      >
        <motion.div
          initial={{ opacity: 0, scale: 0.96 }}
          animate={{ opacity: 1, scale: 1 }}
          transition={{ duration: 0.65, ease: [0.22, 1, 0.36, 1] }}
        >
          <ClassifyWordmark size="clamp(3.3rem, 8vw, 5.8rem)" animated />
        </motion.div>

        <motion.h1
          className="landing-tagline"
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5, delay: 0.12 }}
        >
          Every Comment Has a Signal. Discover It with AI.
        </motion.h1>

        <motion.p
          className="landing-desc"
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5, delay: 0.2 }}
        >
          Analyze toxicity, understand multilingual conversations, and uncover meaningful insights from
          online content — all in one intelligent platform.
        </motion.p>

        <motion.div
          style={{ marginTop: '0.5rem' }}
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5, delay: 0.28 }}
        >
          <NeuButton
            variant="primary"
            icon={ArrowRight}
            onClick={onGetStarted}
            disabled={transitioning}
            className="landing-cta-btn"
            style={{ padding: '0.9rem 2.2rem', fontSize: '0.96rem' }}
          >
            Get Started
          </NeuButton>
        </motion.div>

        <motion.div
          className="landing-highlights"
          aria-label="Platform capabilities"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ duration: 0.6, delay: 0.38 }}
        >
          {HIGHLIGHTS.map(({ icon: Icon, label }) => (
            <div key={label} className="landing-highlight-item">
              <Icon size={14} color="#858585" />
              <span>{label}</span>
            </div>
          ))}
        </motion.div>
      </motion.div>
    </main>
  );
}
