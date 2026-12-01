import React, { useEffect, useState } from 'react';
import { BrowserRouter, Routes, Route } from 'react-router-dom';
import { AnimatePresence, motion } from 'framer-motion';
import { Menu } from 'lucide-react';
import { getHealth } from './services/api';
import ErrorBoundary from './components/common/ErrorBoundary';
import ClassifyWordmark from './components/common/ClassifyWordmark';
import Sidebar from './components/navigation/Sidebar';
import LandingPage from './pages/LandingPage';
import Dashboard from './pages/Dashboard';
import SingleComment from './pages/SingleComment';
import MultilingualAnalysis from './pages/MultilingualAnalysis';
import VideoAnalysis from './pages/VideoAnalysis';
import Analytics from './pages/Analytics';
import HistoryPage from './pages/HistoryPage';
import Settings from './pages/Settings';

export default function App() {
  const [health, setHealth] = useState(null);
  const [entered, setEntered] = useState(() => {
    try {
      return sessionStorage.getItem('classify_entered') === '1';
    } catch {
      return false;
    }
  });
  const [transitioning, setTransitioning] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);

  useEffect(() => {
    const check = async () => {
      const h = await getHealth();
      setHealth(h);
    };
    check();
    const timer = setInterval(check, 20000);
    return () => clearInterval(timer);
  }, []);

  const handleGetStarted = () => {
    const prefersReduced =
      typeof window !== 'undefined' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    if (prefersReduced) {
      try {
        sessionStorage.setItem('classify_entered', '1');
      } catch {}
      setEntered(true);
      return;
    }

    setTransitioning(true);
    setTimeout(() => {
      try {
        sessionStorage.setItem('classify_entered', '1');
      } catch {}
      setEntered(true);
    }, 620);
    setTimeout(() => {
      setTransitioning(false);
    }, 980);
  };

  const handleBackToHome = () => {
    try {
      sessionStorage.removeItem('classify_entered');
    } catch {}
    setMenuOpen(false);
    setEntered(false);
  };

  return (
    <BrowserRouter>
      <ErrorBoundary>
        {/* Cinematic Reveal Overlay */}
        <AnimatePresence>
          {transitioning && (
            <motion.div
              className="cinematic-overlay"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.35 }}
            >
              <motion.div
                initial={{ opacity: 0, scale: 0.9 }}
                animate={{ opacity: [0, 1, 1, 0], scale: [0.9, 1.04, 1.08, 1.16] }}
                transition={{ duration: 0.9, times: [0, 0.3, 0.7, 1], ease: [0.22, 1, 0.36, 1] }}
              >
                <ClassifyWordmark size="clamp(2.6rem, 6vw, 4.4rem)" />
              </motion.div>
            </motion.div>
          )}
        </AnimatePresence>

        {!entered ? (
          <LandingPage onGetStarted={handleGetStarted} transitioning={transitioning} />
        ) : (
          <motion.div
            className="workspace-shell"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ duration: 0.4 }}
          >
            <div className="mobile-topbar">
              <button
                type="button"
                onClick={handleBackToHome}
                style={{ background: 'none', border: 'none', cursor: 'pointer', padding: 0 }}
              >
                <ClassifyWordmark size="1.25rem" />
              </button>
              <button
                type="button"
                className="neu-btn neu-btn-secondary"
                style={{ padding: '0.45rem 0.65rem' }}
                onClick={() => setMenuOpen(true)}
                aria-label="Open navigation menu"
              >
                <Menu size={18} />
              </button>
            </div>

            <Sidebar
              health={health}
              open={menuOpen}
              onClose={() => setMenuOpen(false)}
              onBackToHome={handleBackToHome}
            />

            <div className="main-wrap">
              <main className="main-content">
                <Routes>
                  <Route path="/" element={<Dashboard />} />
                  <Route path="/single" element={<SingleComment />} />
                  <Route path="/multilingual" element={<MultilingualAnalysis />} />
                  <Route path="/video" element={<VideoAnalysis />} />
                  <Route path="/analytics" element={<Analytics />} />
                  <Route path="/history" element={<HistoryPage />} />
                  <Route path="/settings" element={<Settings />} />
                </Routes>
              </main>

              <footer className="app-footer">
                <span>CLASSiFY · AI Comment Intelligence</span>
                <span>DistilBERT 6-Label Classifier · Multilingual TTL · Video Analysis</span>
              </footer>
            </div>
          </motion.div>
        )}
      </ErrorBoundary>
    </BrowserRouter>
  );
}
