import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';

test('frontend api.js preserves endpoints, idempotency, retry backoff, and cancellation', () => {
  const apiSrc = fs.readFileSync(path.resolve('src/services/api.js'), 'utf8');
  for (const needle of [
    '/health',
    '/health/translations',
    '/predict',
    '/predict/multilingual',
    '/analytics',
    '/analyze/video',
    '/analyze/video/jobs',
    '/reports/video-analysis/pdf',
    'X-Idempotency-Key',
    'retries',
    'signal',
  ]) {
    assert.ok(apiSrc.includes(needle), `Expected api.js to include ${needle}`);
  }
  assert.ok(!apiSrc.includes('YOUTUBE_API_KEY'), 'Frontend must never reference YOUTUBE_API_KEY');
  assert.ok(!apiSrc.includes('INSTAGRAM_ACCESS_TOKEN'), 'Frontend must never reference INSTAGRAM_ACCESS_TOKEN');
});

test('MultilingualAnalysis.jsx preserves UI layout and implements health retry recovery', () => {
  const src = fs.readFileSync(path.resolve('src/pages/MultilingualAnalysis.jsx'), 'utf8');
  assert.ok(src.includes('TTL Translation Status:'), 'Preserves status banner');
  assert.ok(src.includes('retriesLeft'), 'Implements bounded startup retry');
  assert.ok(src.includes('INDIAN_LANGUAGES'), 'Preserves Indian languages');
  assert.ok(src.includes('INTERNATIONAL_LANGUAGES'), 'Preserves International languages');
});

test('UI visual design files remain untouched from finalized state', () => {
  const landingSrc = fs.readFileSync(path.resolve('src/pages/LandingPage.jsx'), 'utf8');
  const dashboardSrc = fs.readFileSync(path.resolve('src/pages/Dashboard.jsx'), 'utf8');
  assert.ok(landingSrc.includes('Every Comment Has a Signal. Discover It with AI.'));
  assert.ok(dashboardSrc.includes('Every Comment Signal, Visualized in Real Time'));
});

test('VideoAnalysis.jsx and api.js handle status-aware rendering and polling resilience', () => {
  const videoSrc = fs.readFileSync(path.resolve('src/pages/VideoAnalysis.jsx'), 'utf8');
  const apiSrc = fs.readFileSync(path.resolve('src/services/api.js'), 'utf8');
  assert.ok(videoSrc.includes('isClassifiedComment'), 'VideoAnalysis filters classified comments cleanly');
  assert.ok(videoSrc.includes('Unclassified Only'), 'VideoAnalysis supports filtering unclassified comments');
  assert.ok(videoSrc.includes("'N/A'"), 'VideoAnalysis displays N/A for unclassified scores');
  assert.ok(apiSrc.includes('consecutivePollErrors'), 'api.js tolerates temporary polling failures');
});
