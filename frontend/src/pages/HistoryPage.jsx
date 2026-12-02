import React, { useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import { History, Search, RefreshCw, AlertTriangle } from 'lucide-react';
import { getAnalytics } from '../services/api';
import NeuButton from '../components/buttons/NeuButton';

export default function HistoryPage() {
  const [rows, setRows] = useState([]);
  const [filteredTotal, setFilteredTotal] = useState(0);
  const [offset, setOffset] = useState(0);
  const [search, setSearch] = useState('');
  const [statusFilter, setStatusFilter] = useState('all');
  const [sortBy, setSortBy] = useState('newest');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const pageSize = 15;

  const fetchHistory = async () => {
    setLoading(true);
    setError('');
    try {
      const res = await getAnalytics({
        limit: pageSize,
        offset,
        search,
        moderation_status: statusFilter,
        sort_by: sortBy,
      });
      setRows(res.recent_activity || []);
      setFilteredTotal(Number(res.filtered_comments ?? 0));
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchHistory();
  }, [offset, statusFilter, sortBy]);

  return (
    <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 0.2 }}>
      <div className="page-header">
        <h1 className="page-title">
          <History size={26} /> Classification History
        </h1>
        <p className="page-subtitle">
          Search, filter, and audit persisted single-comment and multilingual toxicity classifications.
        </p>
      </div>

      <div className="neu-card" style={{ marginBottom: '1.25rem' }}>
        <div className="grid-4">
          <div className="neu-inset" style={{ display: 'flex', alignItems: 'center', padding: '0 0.75rem', gap: '0.5rem' }}>
            <Search size={15} color="var(--text-muted)" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') {
                  setOffset(0);
                  fetchHistory();
                }
              }}
              placeholder="Search comment text..."
              style={{ background: 'transparent', border: 'none', width: '100%', padding: '0.72rem 0', outline: 'none' }}
            />
          </div>

          <select
            className="neu-inset neu-select"
            value={statusFilter}
            onChange={(e) => { setStatusFilter(e.target.value); setOffset(0); }}
          >
            <option value="all" style={{ background: '#120e10' }}>All Statuses</option>
            <option value="allow" style={{ background: '#120e10' }}>Allow</option>
            <option value="flag" style={{ background: '#120e10' }}>Flag</option>
            <option value="hide_and_flag" style={{ background: '#120e10' }}>Hide &amp; Flag</option>
          </select>

          <select
            className="neu-inset neu-select"
            value={sortBy}
            onChange={(e) => { setSortBy(e.target.value); setOffset(0); }}
          >
            <option value="newest" style={{ background: '#120e10' }}>Newest First</option>
            <option value="oldest" style={{ background: '#120e10' }}>Oldest First</option>
            <option value="score_high" style={{ background: '#120e10' }}>Highest Score</option>
            <option value="score_low" style={{ background: '#120e10' }}>Lowest Score</option>
          </select>

          <NeuButton variant="primary" icon={RefreshCw} loading={loading} onClick={() => { setOffset(0); fetchHistory(); }}>
            Filter Results
          </NeuButton>
        </div>
      </div>

      {error && (
        <div className="alert-box error" style={{ marginBottom: '1.25rem' }}>
          <AlertTriangle size={18} />
          <span>{error}</span>
        </div>
      )}

      <div className="neu-card">
        <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginBottom: '0.85rem' }}>
          Showing {rows.length ? offset + 1 : 0}–{offset + rows.length} of {filteredTotal} matching records
        </div>

        {rows.length ? (
          <div className="table-wrap">
            <table className="neu-table">
              <thead>
                <tr>
                  <th>ID</th>
                  <th>Comment</th>
                  <th>Verdict</th>
                  <th>Score</th>
                  <th>Action</th>
                  <th>Lang</th>
                  <th>Timestamp</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((row) => {
                  const isToxic = Number(row.toxicity_score) >= 0.5;
                  return (
                    <tr key={row.id}>
                      <td style={{ fontFamily: 'var(--font-mono)' }}>#{row.id}</td>
                      <td style={{ maxWidth: 420, color: 'var(--text-primary)' }}>{row.comment_text}</td>
                      <td>
                        <span className={`status-pill ${isToxic ? 'toxic' : 'clean'}`}>
                          {isToxic ? 'TOXIC' : 'NON-TOXIC'}
                        </span>
                      </td>
                      <td style={{ fontFamily: 'var(--font-mono)', color: isToxic ? '#ef4444' : '#4ade80' }}>
                        {Number(row.toxicity_score).toFixed(4)}
                      </td>
                      <td>{String(row.moderation_status || '').replace(/_/g, ' ')}</td>
                      <td>{row.language_code || 'en'}</td>
                      <td style={{ fontFamily: 'var(--font-mono)', fontSize: '0.78rem' }}>
                        {String(row.created_at || '').slice(0, 19).replace('T', ' ')}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        ) : (
          <p style={{ color: 'var(--text-muted)' }}>
            {loading ? 'Loading records…' : 'No matching classification records found.'}
          </p>
        )}

        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: '1.1rem' }}>
          <NeuButton variant="secondary" disabled={offset === 0} onClick={() => setOffset((o) => Math.max(0, o - pageSize))}>
            Previous
          </NeuButton>
          <NeuButton variant="secondary" disabled={offset + pageSize >= filteredTotal} onClick={() => setOffset((o) => o + pageSize)}>
            Next
          </NeuButton>
        </div>
      </div>
    </motion.div>
  );
}
