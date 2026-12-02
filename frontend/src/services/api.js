import axios from 'axios';

const API_BASE = import.meta.env.VITE_API_URL || '/api';
const API_KEY = import.meta.env.VITE_API_KEY || '';

export const LABELS = [
  'toxic',
  'severe_toxic',
  'obscene',
  'threat',
  'insult',
  'identity_hate',
];

const client = axios.create({
  baseURL: API_BASE,
  timeout: 30000,
  headers: {
    'Content-Type': 'application/json',
    ...(API_KEY ? { 'X-API-Key': API_KEY } : {}),
  },
});

function extractErrorMessage(err, fallback = 'Request failed.') {
  if (err.code === 'ECONNABORTED') {
    return 'Request timed out. The backend may still be processing.';
  }
  if (!err.response) {
    return 'Unable to reach the backend API. Confirm the FastAPI server is running on port 8000.';
  }
  const detail = err.response.data?.detail;
  if (typeof detail === 'string' && detail.trim()) {
    return detail;
  }
  if (Array.isArray(detail) && detail[0]?.msg) {
    return detail[0].msg;
  }
  return `${fallback} (HTTP ${err.response.status})`;
}

export async function getHealth() {
  try {
    const { data } = await client.get('/health', { timeout: 4000 });
    return data;
  } catch {
    return { status: 'unavailable', model_loaded: false };
  }
}

export async function getTranslationHealth() {
  try {
    const { data } = await client.get('/health/translations', { timeout: 4000 });
    return data;
  } catch {
    return { status: 'unavailable', provider: 'none', supported_languages: [] };
  }
}

export async function predictSingleComment(comment) {
  const trimmed = (comment || '').trim();
  if (!trimmed) throw new Error('Comment text cannot be empty.');
  if (trimmed.length > 5000) throw new Error('Comment exceeds 5,000 character limit.');
  try {
    const { data } = await client.post('/predict', { comment: trimmed });
    return data;
  } catch (err) {
    throw new Error(extractErrorMessage(err, 'Single comment classification failed'));
  }
}

export async function predictMultilingualComment(comment, language = null) {
  const trimmed = (comment || '').trim();
  if (!trimmed) throw new Error('Comment text cannot be empty.');
  if (trimmed.length > 5000) throw new Error('Comment exceeds 5,000 character limit.');
  try {
    const { data } = await client.post('/predict/multilingual', {
      comment: trimmed,
      language: language || null,
    });
    return data;
  } catch (err) {
    if (err.response?.status === 503) {
      throw new Error(
        'Multilingual analysis is temporarily unavailable because the translation service could not be reached or authenticated. Please try again later.'
      );
    }
    throw new Error(extractErrorMessage(err, 'Multilingual classification failed'));
  }
}

export async function getAnalytics({
  limit = 20,
  offset = 0,
  sort_by = 'newest',
  search = '',
  moderation_status = 'all',
} = {}) {
  try {
    const { data } = await client.get('/analytics', {
      params: { limit, offset, sort_by, search, moderation_status },
      timeout: 12000,
    });
    return data;
  } catch (err) {
    throw new Error(extractErrorMessage(err, 'Failed to load analytics'));
  }
}

export async function analyzeVideoUrl(url, maxComments = 200) {
  const trimmed = (url || '').trim();
  if (!trimmed) throw new Error('Video URL cannot be empty.');
  try {
    const { data } = await client.post(
      '/analyze/video',
      { url: trimmed, max_comments: maxComments },
      { timeout: 120000 }
    );
    return data;
  } catch (err) {
    throw new Error(extractErrorMessage(err, 'Video comment analysis failed'));
  }
}

export async function downloadVideoPdfReport(reportId) {
  if (!reportId) throw new Error('No completed analysis report ID is available.');
  try {
    const response = await client.post(
      '/reports/video-analysis/pdf',
      { report_id: reportId },
      { responseType: 'blob', timeout: 60000 }
    );
    const disposition = response.headers?.['content-disposition'] || '';
    const match = disposition.match(/filename="([^"]+)"/i);
    const filename = match ? match[1] : 'classify_video_report.pdf';
    return { blob: response.data, filename };
  } catch (err) {
    if (err.response?.data instanceof Blob) {
      try {
        const text = await err.response.data.text();
        const parsed = JSON.parse(text);
        if (parsed?.detail) throw new Error(parsed.detail);
      } catch (inner) {
        if (inner instanceof Error && inner.message && !inner.message.startsWith('Unexpected')) {
          throw inner;
        }
      }
    }
    throw new Error(extractErrorMessage(err, 'PDF report generation failed'));
  }
}
