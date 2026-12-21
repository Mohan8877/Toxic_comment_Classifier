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
  timeout: 45000,
  withCredentials: true,
  headers: {
    'Content-Type': 'application/json',
    ...(API_KEY ? { 'X-API-Key': API_KEY } : {}),
  },
});

function generateIdempotencyKey() {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function extractErrorMessage(err, fallback = 'Request failed.') {
  if (axios.isCancel?.(err) || err.code === 'ERR_CANCELED') {
    return 'Request cancelled.';
  }
  if (err.code === 'ECONNABORTED') {
    return 'Request timed out. The backend may still be processing.';
  }
  if (!err.response) {
    return 'Unable to reach the backend API. Confirm the FastAPI server is running and reachable.';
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

export async function getHealth({ retries = 2 } = {}) {
  for (let attempt = 0; attempt <= retries; attempt += 1) {
    try {
      const { data } = await client.get('/health', { timeout: 10000 });
      return data;
    } catch (err) {
      const status = err.response?.status;
      const transient = !status || status === 502 || status === 503 || status === 504;
      if (!transient || attempt === retries) {
        return { status: 'unavailable', model_loaded: false };
      }
      await sleep(600 * (attempt + 1));
    }
  }
  return { status: 'unavailable', model_loaded: false };
}

export async function getTranslationHealth({ retries = 2 } = {}) {
  for (let attempt = 0; attempt <= retries; attempt += 1) {
    try {
      const { data } = await client.get('/health/translations', { timeout: 10000 });
      return data;
    } catch (err) {
      const status = err.response?.status;
      const transient = !status || status === 502 || status === 503 || status === 504;
      if (!transient || attempt === retries) {
        return { status: 'unavailable', provider: 'none', supported_languages: [], connection_failed: !status };
      }
      await sleep(600 * (attempt + 1));
    }
  }
  return { status: 'unavailable', provider: 'none', supported_languages: [], connection_failed: true };
}

export async function predictSingleComment(comment, { signal, idempotencyKey } = {}) {
  const trimmed = (comment || '').trim();
  if (!trimmed) throw new Error('Comment text cannot be empty.');
  if (trimmed.length > 5000) throw new Error('Comment exceeds 5,000 character limit.');
  try {
    const { data } = await client.post(
      '/predict',
      { comment: trimmed },
      {
        signal,
        headers: { 'X-Idempotency-Key': idempotencyKey || generateIdempotencyKey() },
      }
    );
    return data;
  } catch (err) {
    throw new Error(extractErrorMessage(err, 'Single comment classification failed'));
  }
}

export async function predictMultilingualComment(
  comment,
  language = null,
  { signal, idempotencyKey } = {}
) {
  const trimmed = (comment || '').trim();
  if (!trimmed) throw new Error('Comment text cannot be empty.');
  if (trimmed.length > 5000) throw new Error('Comment exceeds 5,000 character limit.');
  try {
    const { data } = await client.post(
      '/predict/multilingual',
      {
        comment: trimmed,
        language: language || null,
      },
      {
        signal,
        headers: { 'X-Idempotency-Key': idempotencyKey || generateIdempotencyKey() },
      }
    );
    return data;
  } catch (err) {
    if (err.code === 'ECONNABORTED' || err.response?.status === 504) {
      throw new Error('Analysis is taking longer than expected. Please try again.');
    }
    if (err.response?.status === 503) {
      throw new Error('Multilingual analysis is temporarily unavailable. Please try again later.');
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
  signal,
} = {}) {
  try {
    const { data } = await client.get('/analytics', {
      params: { limit, offset, sort_by, search, moderation_status },
      timeout: 15000,
      signal,
    });
    return data;
  } catch (err) {
    throw new Error(extractErrorMessage(err, 'Failed to load analytics'));
  }
}

function maybeBuildFeatureDisabledError(err) {
  const data = err?.response?.data;
  if (data && data.code === 'INSTAGRAM_ANALYSIS_DISABLED') {
    const noticeErr = new Error(
      data.detail ||
        "We're working on Instagram comment analysis. This feature will be available in a future update. You can continue analyzing YouTube videos in the meantime."
    );
    noticeErr.isFeatureDisabled = true;
    noticeErr.featureTitle = data.title || 'Instagram Analysis — Coming Soon';
    noticeErr.featureCode = data.code;
    return noticeErr;
  }
  return null;
}

export async function analyzeVideoUrl(url, maxComments = 200, { signal } = {}) {
  const trimmed = (url || '').trim();
  if (!trimmed) throw new Error('Video URL cannot be empty.');

  // Use async job + polling for larger comment batches to avoid HTTP gateway timeouts
  if (maxComments > 100) {
    try {
      const { data: job } = await client.post(
        '/analyze/video/jobs',
        { url: trimmed, max_comments: maxComments },
        { timeout: 30000, signal }
      );
      const jobId = job?.job_id;
      if (!jobId) throw new Error('Backend did not return a video analysis job ID.');

      const deadline = Date.now() + 600000;
      let consecutivePollErrors = 0;
      while (Date.now() < deadline) {
        if (signal?.aborted) throw new Error('Request cancelled.');
        await sleep(2000);
        let poll;
        try {
          const resp = await client.get(`/analyze/video/jobs/${jobId}`, {
            timeout: 15000,
            signal,
          });
          poll = resp.data;
          consecutivePollErrors = 0;
        } catch (pollErr) {
          if (signal?.aborted || pollErr?.code === 'ERR_CANCELED') {
            throw new Error('Request cancelled.');
          }
          const st = pollErr?.response?.status;
          if (st === 404 || st === 401 || st === 403) {
            throw pollErr;
          }
          consecutivePollErrors += 1;
          if (consecutivePollErrors >= 5) {
            throw pollErr;
          }
          await sleep(1000 * consecutivePollErrors);
          continue;
        }
        if (poll?.status === 'completed' && poll.result) {
          return poll.result;
        }
        if (poll?.status === 'failed') {
          throw new Error(poll.error || 'Video comment analysis failed.');
        }
      }
      throw new Error('Video comment analysis timed out while waiting for completion.');
    } catch (err) {
      const featureErr = maybeBuildFeatureDisabledError(err);
      if (featureErr) throw featureErr;
      if (err instanceof Error && err.message && !err.response && !err.code) {
        throw err;
      }
      throw new Error(extractErrorMessage(err, 'Video comment analysis failed'));
    }
  }

  try {
    const { data } = await client.post(
      '/analyze/video',
      { url: trimmed, max_comments: maxComments },
      { timeout: 120000, signal }
    );
    return data;
  } catch (err) {
    const featureErr = maybeBuildFeatureDisabledError(err);
    if (featureErr) throw featureErr;
    throw new Error(extractErrorMessage(err, 'Video comment analysis failed'));
  }
}

export async function downloadVideoPdfReport(reportId, { signal } = {}) {
  if (!reportId) throw new Error('No completed analysis report ID is available.');
  try {
    const response = await client.post(
      '/reports/video-analysis/pdf',
      { report_id: reportId },
      { responseType: 'blob', timeout: 60000, signal }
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
