import React, { useMemo, useState } from 'react';
import { motion } from 'framer-motion';
import {
  Video,
  Search,
  Download,
  RotateCcw,
  AlertTriangle,
  Info,
  Youtube,
  Instagram,
  Sparkles,
  FileText,
  CheckCircle2,
} from 'lucide-react';
import { analyzeVideoUrl, downloadVideoPdfReport, LABELS } from '../services/api';
import NeuButton from '../components/buttons/NeuButton';
import { PageHeroBanner } from '../components/media/MediaShowcaseCard';
import {
  ToxicDonutChart,
  CategoryDistributionChart,
  SeverityDistributionChart,
} from '../components/charts/AnalyticsCharts';

function detectPlatformPreview(url) {
  const val = (url || '').trim().toLowerCase();
  if (val.includes('youtube.com') || val.includes('youtu.be')) return 'youtube';
  if (val.includes('instagram.com')) return 'instagram';
  return null;
}

export default function VideoAnalysis() {
  const [url, setUrl] = useState('');
  const [maxComments, setMaxComments] = useState(200);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [featureNotice, setFeatureNotice] = useState(null);
  const [report, setReport] = useState(null);
  const [pdfLoading, setPdfLoading] = useState(false);
  const [pdfError, setPdfError] = useState('');
  const [pdfSuccess, setPdfSuccess] = useState('');

  // Filters
  const [filterTox, setFilterTox] = useState('all');
  const [filterCat, setFilterCat] = useState('all');
  const [sortOrder, setSortOrder] = useState('desc');
  const [searchTerm, setSearchTerm] = useState('');
  const [page, setPage] = useState(0);

  const detectedPlatform = detectPlatformPreview(url);

  const handleAnalyze = async (e) => {
    e.preventDefault();
    if (loading || !url.trim()) return;
    setLoading(true);
    setError('');
    setFeatureNotice(null);
    setPage(0);
    try {
      const res = await analyzeVideoUrl(url, maxComments);
      setReport(res);
    } catch (err) {
      setReport(null);
      if (err?.isFeatureDisabled) {
        setError('');
        setFeatureNotice({
          title: err.featureTitle || 'Instagram Analysis — Coming Soon',
          message: err.message,
        });
      } else {
        setFeatureNotice(null);
        setError(err.message);
      }
    } finally {
      setLoading(false);
    }
  };

  const handleReset = () => {
    setUrl('');
    setReport(null);
    setError('');
    setFeatureNotice(null);
    setFilterTox('all');
    setFilterCat('all');
    setSearchTerm('');
    setPage(0);
  };

  const isClassifiedComment = (c) =>
    (c?.status || 'classified') === 'classified' && c?.is_toxic !== null && c?.is_toxic !== undefined && !c?.error;

  const filteredComments = useMemo(() => {
    if (!report?.all_comments) return [];
    let list = [...report.all_comments];
    if (filterTox === 'toxic') list = list.filter((c) => isClassifiedComment(c) && c.is_toxic === true);
    if (filterTox === 'clean') list = list.filter((c) => isClassifiedComment(c) && c.is_toxic === false);
    if (filterTox === 'unclassified') list = list.filter((c) => !isClassifiedComment(c));
    if (filterCat !== 'all') {
      list = list.filter((c) => isClassifiedComment(c) && Number(c.categories?.[filterCat] ?? 0) >= 0.5);
    }
    if (searchTerm.trim()) {
      const q = searchTerm.trim().toLowerCase();
      list = list.filter((c) => String(c.text || '').toLowerCase().includes(q));
    }
    list.sort((a, b) => {
      const sa = isClassifiedComment(a) && a.toxicity_score != null ? Number(a.toxicity_score) : -1;
      const sb = isClassifiedComment(b) && b.toxicity_score != null ? Number(b.toxicity_score) : -1;
      return sortOrder === 'desc' ? sb - sa : sa - sb;
    });
    return list;
  }, [report, filterTox, filterCat, searchTerm, sortOrder]);

  const pageSize = 20;
  const totalPages = Math.max(1, Math.ceil(filteredComments.length / pageSize));
  const pagedComments = filteredComments.slice(page * pageSize, (page + 1) * pageSize);

  const handleDownloadPdf = async () => {
    if (pdfLoading || !report?.report_id) return;
    setPdfLoading(true);
    setPdfError('');
    setPdfSuccess('');
    try {
      const { blob, filename } = await downloadVideoPdfReport(report.report_id);
      const link = document.createElement('a');
      const objectUrl = URL.createObjectURL(blob);
      link.href = objectUrl;
      link.download = filename;
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(objectUrl);
      setPdfSuccess(`Downloaded ${filename}`);
    } catch (err) {
      setPdfError(err.message);
    } finally {
      setPdfLoading(false);
    }
  };

  const downloadJson = () => {
    if (!report) return;
    const blob = new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' });
    const link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.download = `toxiguard_${report.metadata?.platform || 'video'}_${report.metadata?.video_id || 'report'}.json`;
    link.click();
    URL.revokeObjectURL(link.href);
  };

  const downloadCsv = () => {
    if (!report?.all_comments) return;
    const headers = ['comment_id', 'author', 'text', 'is_toxic', 'toxicity_score', 'moderation_action', ...LABELS];
    const escapeCsv = (val) => `"${String(val ?? '').replace(/"/g, '""')}"`;
    const rows = report.all_comments.map((c) => [
      c.comment_id,
      c.author || '',
      c.text || '',
      c.is_toxic,
      Number(c.toxicity_score || 0).toFixed(4),
      c.moderation_action || '',
      ...LABELS.map((l) => Number(c.categories?.[l] || 0).toFixed(4)),
    ]);
    const csv = [headers.join(','), ...rows.map((r) => r.map(escapeCsv).join(','))].join('\n');
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
    const link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.download = `toxiguard_${report.metadata?.platform || 'video'}_comments.csv`;
    link.click();
    URL.revokeObjectURL(link.href);
  };

  return (
    <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 0.2 }}>
      <PageHeroBanner
        icon={Video}
        eyebrow="Audience & Creator Comment Intelligence"
        title="Social Media Video Comment Analysis"
        subtitle="Analyze YouTube and Instagram video URLs through the official API pipeline and DistilBERT toxicity engine."
        imageSrc="/media/workspace-hero.jpg"
        videoSrc="/media/network-motion.webm"
      />

      {/* Platform Visual Showcase */}
      <div className="platform-showcase-grid">
        <div className={`platform-tile ${detectedPlatform === 'youtube' ? 'active' : ''}`}>
          <img
            src="/media/youtube-creator.jpg"
            alt="YouTube video creator studio camera"
            loading="lazy"
            className="platform-tile-img"
            onError={(e) => { e.currentTarget.style.display = 'none'; }}
          />
          <div className="platform-tile-overlay" />
          <div className="platform-tile-content">
            <div>
              <div className="media-card-eyebrow">YouTube Data API v3</div>
              <div style={{ fontSize: '1rem', fontWeight: 700, marginTop: '0.15rem' }}>
                YouTube Comment Analysis
              </div>
              <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)', marginTop: '0.15rem' }}>
                Creator threads, live scores &amp; PDF moderation export
              </div>
            </div>
            <Youtube size={20} color="#FFFFFF" />
          </div>
        </div>

        <div className={`platform-tile ${detectedPlatform === 'instagram' ? 'active' : ''}`}>
          <img
            src="/media/instagram-social.jpg"
            alt="Social media creator studio microphone"
            loading="lazy"
            className="platform-tile-img"
            onError={(e) => { e.currentTarget.style.display = 'none'; }}
          />
          <div className="platform-tile-overlay" />
          <div className="platform-tile-content">
            <div>
              <div className="media-card-eyebrow">Instagram Graph Integration</div>
              <div style={{ fontSize: '1rem', fontWeight: 700, marginTop: '0.15rem' }}>
                Instagram Comment Analysis
              </div>
              <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)', marginTop: '0.15rem' }}>
                Reels &amp; post discussions with authorized API access
              </div>
            </div>
            <Instagram size={20} color="#FFFFFF" />
          </div>
        </div>
      </div>

      {/* URL Input Card */}
      <form onSubmit={handleAnalyze} className="neu-card">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.6rem', flexWrap: 'wrap', gap: '0.5rem' }}>
          <label htmlFor="video-url-input" style={{ fontSize: '0.84rem', fontWeight: 600, color: 'var(--text-secondary)' }}>
            Video URL (YouTube or Instagram)
          </label>
          {detectedPlatform && (
            <span className="status-pill info">
              {detectedPlatform === 'youtube' ? <Youtube size={13} /> : <Instagram size={13} />}
              Detected: {detectedPlatform.toUpperCase()}
            </span>
          )}
        </div>

        <input
          id="video-url-input"
          type="url"
          className="neu-inset neu-input"
          value={url}
          onChange={(e) => {
            setUrl(e.target.value);
            if (featureNotice) setFeatureNotice(null);
          }}
          placeholder="https://www.youtube.com/watch?v=... or https://www.instagram.com/reel/..."
        />

        <div style={{ marginTop: '1rem', display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '1rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
            <label htmlFor="max-comments-range" style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
              Max comments: <strong style={{ fontFamily: 'var(--font-mono)', color: 'var(--text-primary)' }}>{maxComments}</strong>
            </label>
            <input
              id="max-comments-range"
              type="range"
              min={10}
              max={500}
              step={10}
              value={maxComments}
              onChange={(e) => setMaxComments(Number(e.target.value))}
              style={{ accentColor: '#FFFFFF' }}
            />
          </div>

          <div style={{ display: 'flex', gap: '0.75rem', flexWrap: 'wrap' }}>
            <NeuButton type="button" variant="secondary" icon={RotateCcw} onClick={handleReset}>
              Clear
            </NeuButton>
            <NeuButton type="submit" variant="primary" icon={Sparkles} loading={loading} disabled={!url.trim()}>
              Analyze Video
            </NeuButton>
          </div>
        </div>
      </form>

      {featureNotice && (
        <div className="alert-box info" style={{ marginTop: '1.25rem', alignItems: 'flex-start' }}>
          <Info size={18} style={{ flexShrink: 0, marginTop: '0.15rem' }} />
          <div>
            <div style={{ fontWeight: 700, marginBottom: '0.25rem' }}>{featureNotice.title}</div>
            <div>{featureNotice.message}</div>
          </div>
        </div>
      )}

      {error && (
        <div className="alert-box error" style={{ marginTop: '1.25rem' }}>
          <AlertTriangle size={18} />
          <span>{error}</span>
        </div>
      )}

      {report && (
        <div style={{ marginTop: '1.5rem', display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
          {/* Video Overview */}
          <div className="neu-card neu-card-active">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: '1rem' }}>
              <div>
                <span className="status-pill neutral" style={{ marginBottom: '0.55rem' }}>
                  {report.metadata?.platform?.toUpperCase()} · {report.retrieval_status}
                </span>
                <h2 style={{ fontSize: '1.25rem', fontWeight: 700 }}>
                  {report.metadata?.title || `Media ID: ${report.metadata?.video_id}`}
                </h2>
                {report.metadata?.channel && (
                  <p style={{ color: 'var(--text-secondary)', fontSize: '0.86rem', marginTop: '0.2rem' }}>
                    Channel: {report.metadata.channel}
                  </p>
                )}
              </div>

              {report.report_id && (
                <div style={{ display: 'flex', gap: '0.65rem', flexWrap: 'wrap' }}>
                  <NeuButton
                    variant="primary"
                    icon={FileText}
                    loading={pdfLoading}
                    disabled={pdfLoading}
                    onClick={handleDownloadPdf}
                  >
                    Download PDF Report
                  </NeuButton>
                  {report.total_analyzed > 0 && (
                    <>
                      <NeuButton variant="secondary" icon={Download} onClick={downloadJson}>
                        Export JSON
                      </NeuButton>
                      <NeuButton variant="secondary" icon={Download} onClick={downloadCsv}>
                        Download CSV
                      </NeuButton>
                    </>
                  )}
                </div>
              )}
            </div>

            {pdfSuccess && (
              <div className="alert-box success" style={{ marginTop: '1rem' }}>
                <CheckCircle2 size={18} />
                <span>{pdfSuccess}</span>
              </div>
            )}

            {pdfError && (
              <div className="alert-box error" style={{ marginTop: '1rem' }}>
                <AlertTriangle size={18} />
                <span>{pdfError}</span>
              </div>
            )}

            {report.retrieval_error && (
              <div className="alert-box info" style={{ marginTop: '1rem' }}>
                <Info size={18} color="#ef4444" />
                <span>{report.retrieval_error}</span>
              </div>
            )}
          </div>

          {report.total_retrieved > 0 && (
            <>
              {/* Statistics */}
              <div className="grid-4">
                <div className="neu-card">
                  <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>Retrieved / Analyzed</div>
                  <div style={{ fontSize: '1.6rem', fontWeight: 800, fontFamily: 'var(--font-mono)', marginTop: '0.25rem' }}>
                    {report.total_retrieved} / {report.total_analyzed}
                  </div>
                </div>
                <div className="neu-card" style={{ borderColor: 'rgba(239,68,68,0.45)' }}>
                  <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>Toxic Comments</div>
                  <div style={{ fontSize: '1.6rem', fontWeight: 800, fontFamily: 'var(--font-mono)', color: '#ef4444', marginTop: '0.25rem' }}>
                    {report.toxic_count}
                  </div>
                </div>
                <div className="neu-card" style={{ borderColor: 'rgba(34,197,94,0.4)' }}>
                  <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>Non-Toxic Comments</div>
                  <div style={{ fontSize: '1.6rem', fontWeight: 800, fontFamily: 'var(--font-mono)', color: '#4ade80', marginTop: '0.25rem' }}>
                    {report.non_toxic_count}
                  </div>
                </div>
                <div className="neu-card">
                  <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>Toxicity Rate</div>
                  <div
                    style={{
                      fontSize: '1.6rem',
                      fontWeight: 800,
                      fontFamily: 'var(--font-mono)',
                      color: report.total_analyzed === 0 ? 'var(--text-muted)' : (report.toxicity_rate >= 0.3 ? '#ef4444' : '#4ade80'),
                      marginTop: '0.25rem',
                    }}
                  >
                    {report.total_analyzed > 0 ? `${(report.toxicity_rate * 100).toFixed(1)}%` : 'N/A'}
                  </div>
                </div>
              </div>

              {(report.total_failed > 0 || report.skipped_count > 0) && (
                <div className="alert-box info">
                  <Info size={18} />
                  <span>
                    Analysis coverage: {report.total_analyzed} classified, {report.skipped_count || 0} skipped (empty/emoji-only/non-linguistic), {report.total_failed || 0} failed/unsupported out of {report.total_retrieved} retrieved.
                  </span>
                </div>
              )}

              {/* Charts */}
              <div className="grid-3">
                <div className="neu-card">
                  <h3 style={{ fontSize: '0.95rem', fontWeight: 700, marginBottom: '0.75rem' }}>Toxic vs. Non-Toxic</h3>
                  <ToxicDonutChart toxic={report.toxic_count} nonToxic={report.non_toxic_count} />
                </div>
                <div className="neu-card">
                  <h3 style={{ fontSize: '0.95rem', fontWeight: 700, marginBottom: '0.75rem' }}>Category Breakdown</h3>
                  <CategoryDistributionChart distribution={report.category_breakdown} />
                </div>
                <div className="neu-card">
                  <h3 style={{ fontSize: '0.95rem', fontWeight: 700, marginBottom: '0.75rem' }}>Severity Distribution</h3>
                  <SeverityDistributionChart comments={report.all_comments} />
                </div>
              </div>

              {/* Filter & Comment Table */}
              <div className="neu-card">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1rem', flexWrap: 'wrap', gap: '0.5rem' }}>
                  <h3 style={{ fontSize: '1rem', fontWeight: 700 }}>Analyzed Comments ({filteredComments.length})</h3>
                </div>

                <div className="grid-4" style={{ marginBottom: '1rem' }}>
                  <select className="neu-inset neu-select" value={filterTox} onChange={(e) => { setFilterTox(e.target.value); setPage(0); }}>
                    <option value="all" style={{ background: '#120e10' }}>All Comments</option>
                    <option value="toxic" style={{ background: '#120e10' }}>Toxic Only</option>
                    <option value="clean" style={{ background: '#120e10' }}>Non-Toxic Only</option>
                    <option value="unclassified" style={{ background: '#120e10' }}>Unclassified Only</option>
                  </select>

                  <select className="neu-inset neu-select" value={filterCat} onChange={(e) => { setFilterCat(e.target.value); setPage(0); }}>
                    <option value="all" style={{ background: '#120e10' }}>All Categories</option>
                    {LABELS.map((l) => (
                      <option key={l} value={l} style={{ background: '#120e10' }}>
                        {l.replace(/_/g, ' ').toUpperCase()}
                      </option>
                    ))}
                  </select>

                  <select className="neu-inset neu-select" value={sortOrder} onChange={(e) => setSortOrder(e.target.value)}>
                    <option value="desc" style={{ background: '#120e10' }}>Highest Score First</option>
                    <option value="asc" style={{ background: '#120e10' }}>Lowest Score First</option>
                  </select>

                  <div className="neu-inset" style={{ display: 'flex', alignItems: 'center', padding: '0 0.75rem', gap: '0.5rem' }}>
                    <Search size={15} color="var(--text-muted)" />
                    <input
                      type="text"
                      value={searchTerm}
                      onChange={(e) => { setSearchTerm(e.target.value); setPage(0); }}
                      placeholder="Search comments..."
                      style={{ background: 'transparent', border: 'none', width: '100%', padding: '0.7rem 0', outline: 'none' }}
                    />
                  </div>
                </div>

                <div className="table-wrap">
                  <table className="neu-table">
                    <thead>
                      <tr>
                        <th>Comment</th>
                        <th>Verdict</th>
                        <th>Score</th>
                        <th>Action</th>
                      </tr>
                    </thead>
                    <tbody>
                      {pagedComments.map((c, idx) => {
                        const classified = isClassifiedComment(c);
                        const statusLabel = classified
                          ? (c.is_toxic ? 'TOXIC' : 'NON-TOXIC')
                          : String(c.status || 'unclassified').replace(/_/g, ' ').toUpperCase();
                        const pillClass = classified ? (c.is_toxic ? 'toxic' : 'clean') : 'neutral';
                        const scoreDisplay = classified && c.toxicity_score != null ? Number(c.toxicity_score).toFixed(4) : 'N/A';
                        const scoreColor = !classified ? 'var(--text-muted)' : (c.is_toxic ? '#ef4444' : '#4ade80');
                        const actionDisplay = classified
                          ? String(c.moderation_action || '').replace(/_/g, ' ')
                          : (c.error || String(c.moderation_action || c.status || '').replace(/_/g, ' '));
                        return (
                          <tr key={c.comment_id || idx}>
                            <td style={{ maxWidth: 520, color: 'var(--text-primary)' }}>{c.text}</td>
                            <td>
                              <span className={`status-pill ${pillClass}`}>
                                {statusLabel}
                              </span>
                            </td>
                            <td style={{ fontFamily: 'var(--font-mono)', color: scoreColor }}>
                              {scoreDisplay}
                            </td>
                            <td>{actionDisplay}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>

                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: '1rem' }}>
                  <NeuButton variant="secondary" disabled={page === 0} onClick={() => setPage((p) => Math.max(0, p - 1))}>
                    Previous
                  </NeuButton>
                  <span style={{ fontSize: '0.82rem', color: 'var(--text-muted)' }}>
                    Page {page + 1} of {totalPages}
                  </span>
                  <NeuButton variant="secondary" disabled={page + 1 >= totalPages} onClick={() => setPage((p) => p + 1)}>
                    Next
                  </NeuButton>
                </div>
              </div>
            </>
          )}
        </div>
      )}
    </motion.div>
  );
}
