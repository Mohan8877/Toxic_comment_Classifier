"""
Video Comment Analysis Service
===============================
Retrieves comments from YouTube (Data API v3) and authorized Instagram
professional accounts (Meta Graph API) and classifies them through the
shared multilingual + DistilBERT toxicity pipeline.

No scraping, browser cookies, or authentication bypass is performed.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from urllib import error, parse, request as urllib_request

from src.config import (
    META_GRAPH_API_VERSION,
    SUPPORTED_LANGUAGES,
    TRANSLATION_CONCURRENCY,
    is_instagram_analysis_enabled,
)

logger = logging.getLogger("toxic_api.video")

# ---------------------------------------------------------------------------
# Domain types
# ---------------------------------------------------------------------------


@dataclass
class VideoMetadata:
    platform: str
    url: str
    video_id: str
    title: str | None = None
    channel: str | None = None
    description: str | None = None
    published_at: str | None = None
    retrieval_status: str = "unknown"


@dataclass
class RetrievedComment:
    comment_id: str
    text: str
    author: str | None = None
    like_count: int = 0
    published_at: str | None = None
    is_reply: bool = False


@dataclass
class VideoCommentFetchResult:
    metadata: VideoMetadata
    comments: list[RetrievedComment] = field(default_factory=list)
    total_retrieved: int = 0
    retrieval_error: str | None = None
    retrieval_status: str = "ok"


@dataclass
class CommentAnalysisResult:
    comment: RetrievedComment
    is_toxic: bool | None
    toxicity_score: float | None
    categories: dict[str, float]
    moderation_action: str
    error: str | None = None
    detected_language_code: str | None = None
    translated_text: str | None = None
    translation_performed: bool = False
    status: str = "classified"  # classified | translation_failed | unsupported | skipped | inference_failed


@dataclass
class VideoAnalysisReport:
    metadata: VideoMetadata
    retrieval_status: str
    total_retrieved: int
    total_analyzed: int
    total_failed: int
    toxic_count: int
    non_toxic_count: int
    toxicity_rate: float
    category_breakdown: dict[str, int]
    comment_results: list[CommentAnalysisResult]
    top_toxic_comments: list[CommentAnalysisResult]
    generated_at: str
    translation_failures: int = 0
    unsupported_count: int = 0
    skipped_count: int = 0
    replies_count: int = 0
    language_distribution: dict[str, int] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Platform detection with strict hostname validation
# ---------------------------------------------------------------------------

_YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
    "www.youtu.be",
}

_INSTAGRAM_HOSTS = {
    "instagram.com",
    "www.instagram.com",
    "m.instagram.com",
}

_YT_ID_RE = re.compile(r"^[A-Za-z0-9_\-]{11}$")
_IG_ID_RE = re.compile(r"^/(?:p|reel|tv)/([A-Za-z0-9_\-]+)")


def detect_platform(url: str) -> tuple[str, str | None]:
    """Return (platform_name, media_id) or ('unsupported', None) with strict host checks."""
    if not isinstance(url, str):
        return "unsupported", None
    raw = url.strip()
    if not raw:
        return "unsupported", None

    try:
        parsed = parse.urlparse(raw)
    except Exception:
        return "unsupported", None

    if parsed.scheme.lower() not in {"http", "https"}:
        return "unsupported", None

    host = (parsed.hostname or "").lower()
    path = parsed.path or ""

    if host in _YOUTUBE_HOSTS:
        if host in {"youtu.be", "www.youtu.be"}:
            vid = path.lstrip("/").split("/")[0]
            if _YT_ID_RE.match(vid):
                return "youtube", vid
            return "unsupported", None

        if path.startswith("/watch"):
            qs = parse.parse_qs(parsed.query)
            vid = (qs.get("v") or [""])[0]
            if _YT_ID_RE.match(vid):
                return "youtube", vid
            return "unsupported", None

        for prefix in ("/shorts/", "/embed/", "/live/"):
            if path.startswith(prefix):
                vid = path[len(prefix):].split("/")[0]
                if _YT_ID_RE.match(vid):
                    return "youtube", vid
        return "unsupported", None

    if host in _INSTAGRAM_HOSTS:
        m = _IG_ID_RE.match(path)
        if m:
            return "instagram", m.group(1)
        return "unsupported", None

    return "unsupported", None


# ---------------------------------------------------------------------------
# Base fetcher
# ---------------------------------------------------------------------------


class CommentFetcher(ABC):
    @abstractmethod
    def fetch(self, media_id: str, url: str, max_comments: int = 500) -> VideoCommentFetchResult:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# YouTube fetcher (YouTube Data API v3)
# ---------------------------------------------------------------------------

_YOUTUBE_API_BASE = "https://www.googleapis.com/youtube/v3"


def _parse_google_error(body: str, http_code: int) -> tuple[str, str]:
    """Return (reason_code, sanitized_message) from a Google API JSON error payload."""
    reason = ""
    message = f"YouTube API returned HTTP {http_code}."
    try:
        parsed = json.loads(body)
        err_obj = parsed.get("error") or {}
        errors = err_obj.get("errors") or []
        if errors and isinstance(errors[0], dict):
            reason = str(errors[0].get("reason") or "")
        raw_msg = str(err_obj.get("message") or "")
        if raw_msg and "key=" not in raw_msg.lower():
            message = raw_msg[:240]
    except Exception:
        pass
    return reason, message


class YouTubeCommentFetcher(CommentFetcher):
    def __init__(self, api_key: str, *, include_replies: bool = True):
        if not api_key or not api_key.strip():
            raise ValueError("YOUTUBE_API_KEY is required for YouTube comment retrieval.")
        self._api_key = api_key.strip()
        self._include_replies = include_replies

    def _get(self, path: str, params: dict) -> dict:
        req_params = dict(params)
        req_params["key"] = self._api_key
        query_string = parse.urlencode(req_params)
        url = f"{_YOUTUBE_API_BASE}/{path}?{query_string}"
        req = urllib_request.Request(url, headers={"Accept": "application/json"})
        try:
            with urllib_request.urlopen(req, timeout=15) as response:
                return json.loads(response.read().decode("utf-8"))
        except error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8")[:1000]
            except Exception:
                pass
            reason, msg = _parse_google_error(body, exc.code)
            if reason == "commentsDisabled":
                raise RuntimeError("commentsDisabled: Comments are disabled for this video.") from exc
            if reason in {"quotaExceeded", "dailyLimitExceeded", "rateLimitExceeded"}:
                raise RuntimeError("quotaExceeded: YouTube Data API quota exceeded. Try again later.") from exc
            if reason in {"keyInvalid", "accessNotConfigured", "ipRefererBlocked"}:
                raise RuntimeError("keyInvalid: YOUTUBE_API_KEY is invalid or restricted.") from exc
            if exc.code == 403 and "disabled" in msg.lower():
                raise RuntimeError("commentsDisabled: Comments are disabled for this video.") from exc
            if exc.code == 403:
                raise RuntimeError(f"YouTube API access forbidden ({reason or 'HTTP 403'}): {msg}") from exc
            raise RuntimeError(f"YouTube API returned HTTP {exc.code}: {msg}") from exc
        except error.URLError as exc:
            raise RuntimeError("YouTube API is unreachable. Check network connectivity.") from exc

    def _fetch_video_metadata(self, video_id: str, url: str) -> VideoMetadata:
        try:
            data = self._get("videos", {"part": "snippet,status", "id": video_id})
            items = data.get("items", [])
            if not items:
                return VideoMetadata(
                    platform="youtube",
                    url=url,
                    video_id=video_id,
                    retrieval_status="not_found",
                )
            snippet = items[0].get("snippet", {})
            status = items[0].get("status", {})
            privacy = status.get("privacyStatus", "public")
            if privacy in {"private", "unlisted"}:
                return VideoMetadata(
                    platform="youtube",
                    url=url,
                    video_id=video_id,
                    title=snippet.get("title"),
                    channel=snippet.get("channelTitle"),
                    retrieval_status="private",
                )
            return VideoMetadata(
                platform="youtube",
                url=url,
                video_id=video_id,
                title=snippet.get("title"),
                channel=snippet.get("channelTitle"),
                description=(snippet.get("description") or "")[:300],
                published_at=snippet.get("publishedAt"),
                retrieval_status="ok",
            )
        except RuntimeError as exc:
            if "keyInvalid" in str(exc) or "quotaExceeded" in str(exc):
                raise
            logger.warning("Video metadata fetch failed: %s", exc)
            return VideoMetadata(
                platform="youtube",
                url=url,
                video_id=video_id,
                retrieval_status="metadata_error",
            )
        except Exception as exc:
            logger.warning("Video metadata fetch failed: %s", type(exc).__name__)
            return VideoMetadata(
                platform="youtube",
                url=url,
                video_id=video_id,
                retrieval_status="metadata_error",
            )

    def fetch(self, video_id: str, url: str, max_comments: int = 500) -> VideoCommentFetchResult:
        metadata = self._fetch_video_metadata(video_id, url)
        if metadata.retrieval_status in {"not_found", "private"}:
            return VideoCommentFetchResult(
                metadata=metadata,
                retrieval_error=f"Video is {metadata.retrieval_status} or inaccessible.",
                retrieval_status=metadata.retrieval_status,
            )

        comments: list[RetrievedComment] = []
        seen_ids: set[str] = set()
        page_token: str | None = None
        max_pages = max(1, min(50, (max_comments // 100) + 1))

        for page_num in range(max_pages):
            if len(comments) >= max_comments:
                break
            params: dict[str, Any] = {
                "part": "snippet,replies" if self._include_replies else "snippet",
                "videoId": video_id,
                "maxResults": min(100, max_comments - len(comments)),
                "order": "relevance",
                "textFormat": "plainText",
            }
            if page_token:
                params["pageToken"] = page_token

            try:
                data = self._get("commentThreads", params)
            except RuntimeError as exc:
                error_msg = str(exc)
                if error_msg.startswith("commentsDisabled"):
                    return VideoCommentFetchResult(
                        metadata=metadata,
                        comments=comments,
                        total_retrieved=len(comments),
                        retrieval_error="Comments are disabled for this video.",
                        retrieval_status="comments_disabled" if not comments else "partial",
                    )
                return VideoCommentFetchResult(
                    metadata=metadata,
                    comments=comments,
                    total_retrieved=len(comments),
                    retrieval_error=error_msg,
                    retrieval_status="api_error",
                )

            for item in data.get("items", []):
                if len(comments) >= max_comments:
                    break
                top = item.get("snippet", {}).get("topLevelComment", {})
                snippet = top.get("snippet", {})
                cid = str(top.get("id", "") or "")
                text = (snippet.get("textOriginal") or snippet.get("textDisplay") or "").strip()
                if text and (not cid or cid not in seen_ids):
                    if cid:
                        seen_ids.add(cid)
                    comments.append(
                        RetrievedComment(
                            comment_id=cid,
                            text=text,
                            author=snippet.get("authorDisplayName"),
                            like_count=int(snippet.get("likeCount", 0)),
                            published_at=snippet.get("publishedAt"),
                            is_reply=False,
                        )
                    )

                if self._include_replies and len(comments) < max_comments:
                    replies = (item.get("replies") or {}).get("comments") or []
                    for reply in replies:
                        if len(comments) >= max_comments:
                            break
                        r_snip = reply.get("snippet", {})
                        r_id = str(reply.get("id", "") or "")
                        r_text = (r_snip.get("textOriginal") or r_snip.get("textDisplay") or "").strip()
                        if not r_text or (r_id and r_id in seen_ids):
                            continue
                        if r_id:
                            seen_ids.add(r_id)
                        comments.append(
                            RetrievedComment(
                                comment_id=r_id,
                                text=r_text,
                                author=r_snip.get("authorDisplayName"),
                                like_count=int(r_snip.get("likeCount", 0)),
                                published_at=r_snip.get("publishedAt"),
                                is_reply=True,
                            )
                        )

            page_token = data.get("nextPageToken")
            if not page_token:
                break
            if page_num < max_pages - 1:
                time.sleep(0.1)

        metadata.retrieval_status = "ok" if comments else "empty"
        return VideoCommentFetchResult(
            metadata=metadata,
            comments=comments,
            total_retrieved=len(comments),
            retrieval_status=metadata.retrieval_status,
        )


# ---------------------------------------------------------------------------
# Instagram fetcher (Official Meta Graph API for authorized professional accounts)
# ---------------------------------------------------------------------------


def _parse_meta_error(body: str, http_code: int) -> tuple[int | None, str]:
    code = None
    msg = f"Meta Graph API returned HTTP {http_code}."
    try:
        parsed = json.loads(body)
        err = parsed.get("error") or {}
        code = err.get("code")
        raw_msg = str(err.get("message") or "")
        if raw_msg and "access_token" not in raw_msg.lower():
            msg = raw_msg[:240]
    except Exception:
        pass
    return code, msg


class InstagramCommentFetcher(CommentFetcher):
    """
    Official Meta Graph API integration for authorized Instagram professional
    accounts (requires INSTAGRAM_ACCESS_TOKEN with instagram_business_basic /
    instagram_business_manage_comments or Meta App Review approval).
    Falls back to an honest capability-limitation report when no token is configured.
    """

    def __init__(self, access_token: str | None = None, api_version: str | None = None):
        self._token = (access_token if access_token is not None else os.getenv("INSTAGRAM_ACCESS_TOKEN", "")).strip()
        self._version = (api_version or META_GRAPH_API_VERSION or "v21.0").strip().lstrip("/")
        # EAA... tokens come from Facebook Login / Meta Unified Login -> graph.facebook.com
        # IG... tokens come from Instagram Login -> graph.instagram.com
        self._is_fb_token = self._token.startswith("EAA")
        host = "graph.facebook.com" if self._is_fb_token else "graph.instagram.com"
        self._base_url = f"https://{host}/{self._version}"

    def _get(self, path_or_url: str, params: dict | None = None) -> dict:
        if path_or_url.startswith("https://"):
            url = path_or_url
        else:
            req_params = dict(params or {})
            req_params["access_token"] = self._token
            url = f"{self._base_url}/{path_or_url.lstrip('/')}?{parse.urlencode(req_params)}"

        req = urllib_request.Request(url, headers={"Accept": "application/json"})
        try:
            with urllib_request.urlopen(req, timeout=15) as response:
                return json.loads(response.read().decode("utf-8"))
        except error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8")[:1000]
            except Exception:
                pass
            err_code, msg = _parse_meta_error(body, exc.code)
            if exc.code == 401 or err_code == 190:
                raise RuntimeError(f"token_expired: Instagram access token is invalid or expired ({msg}).") from exc
            if exc.code == 403 or err_code in {10, 200}:
                raise RuntimeError(
                    f"permission_denied: Missing Instagram permissions (instagram_business_basic / instagram_business_manage_comments): {msg}"
                ) from exc
            if exc.code == 429 or err_code in {4, 17, 32, 613}:
                raise RuntimeError("quota_exceeded: Meta Graph API rate limit exceeded. Try again later.") from exc
            raise RuntimeError(f"Meta Graph API returned HTTP {exc.code}: {msg}") from exc
        except error.URLError as exc:
            raise RuntimeError("Meta Graph API is unreachable. Check network connectivity.") from exc

    def _resolve_ig_user_id(self) -> str:
        if not self._is_fb_token:
            return "me"
        data = self._get("me/accounts", {"fields": "id,instagram_business_account{id}"})
        for page in data.get("data", []):
            ig_acct = page.get("instagram_business_account")
            if isinstance(ig_acct, dict) and ig_acct.get("id"):
                return str(ig_acct["id"])
        raise RuntimeError(
            "permission_denied: No linked Instagram Professional Account found via Facebook Pages "
            "(grant pages_show_list and link an Instagram Business/Creator account to a Facebook Page)."
        )

    def _find_authorized_media(self, shortcode: str) -> dict | None:
        ig_user_id = self._resolve_ig_user_id()
        next_target: str | None = f"{ig_user_id}/media"
        params: dict[str, Any] | None = {
            "fields": "id,caption,media_type,permalink,timestamp",
            "limit": 50,
        }
        for _ in range(10):
            if not next_target:
                break
            data = self._get(next_target, params)
            params = None
            for item in data.get("data", []):
                permalink = str(item.get("permalink") or "")
                media_id = str(item.get("id") or "")
                if f"/{shortcode}" in permalink or media_id == shortcode:
                    return item
            next_target = (data.get("paging") or {}).get("next")
        return None

    def fetch(self, media_id: str, url: str, max_comments: int = 500) -> VideoCommentFetchResult:
        if not self._token:
            metadata = VideoMetadata(
                platform="instagram",
                url=url,
                video_id=media_id,
                retrieval_status="api_not_available",
            )
            return VideoCommentFetchResult(
                metadata=metadata,
                comments=[],
                total_retrieved=0,
                retrieval_error=(
                    "Instagram comment retrieval requires an approved Meta Business App with "
                    "'instagram_business_manage_comments' permission and INSTAGRAM_ACCESS_TOKEN configured. "
                    "Public Instagram URLs cannot be scraped without authorization."
                ),
                retrieval_status="api_not_available",
            )

        try:
            media_obj = self._find_authorized_media(media_id)
        except RuntimeError as exc:
            msg = str(exc)
            status_code = "api_error"
            if msg.startswith("token_expired"):
                status_code = "token_expired"
            elif msg.startswith("permission_denied"):
                status_code = "permission_denied"
            elif msg.startswith("quota_exceeded"):
                status_code = "quota_exceeded"
            return VideoCommentFetchResult(
                metadata=VideoMetadata(platform="instagram", url=url, video_id=media_id, retrieval_status=status_code),
                retrieval_error=msg,
                retrieval_status=status_code,
            )

        if not media_obj:
            return VideoCommentFetchResult(
                metadata=VideoMetadata(platform="instagram", url=url, video_id=media_id, retrieval_status="not_found"),
                retrieval_error="Media not found in the authorized Instagram account. Only media owned by the authenticated professional account can be accessed.",
                retrieval_status="not_found",
            )

        ig_media_id = str(media_obj["id"])
        metadata = VideoMetadata(
            platform="instagram",
            url=url,
            video_id=ig_media_id,
            title=(media_obj.get("caption") or "")[:120] or f"Instagram {media_obj.get('media_type', 'Media')}",
            published_at=media_obj.get("timestamp"),
            retrieval_status="ok",
        )

        comments: list[RetrievedComment] = []
        seen_ids: set[str] = set()
        next_target: str | None = f"{ig_media_id}/comments"
        params: dict[str, Any] | None = {
            "fields": "id,text,username,like_count,timestamp,replies{id,text,username,like_count,timestamp}",
            "limit": min(100, max_comments),
        }

        for _ in range(20):
            if not next_target or len(comments) >= max_comments:
                break
            try:
                data = self._get(next_target, params)
                params = None
            except RuntimeError as exc:
                return VideoCommentFetchResult(
                    metadata=metadata,
                    comments=comments,
                    total_retrieved=len(comments),
                    retrieval_error=str(exc),
                    retrieval_status="api_error" if not comments else "partial",
                )

            for item in data.get("data", []):
                if len(comments) >= max_comments:
                    break
                cid = str(item.get("id") or "")
                text = str(item.get("text") or "").strip()
                if text and (not cid or cid not in seen_ids):
                    if cid:
                        seen_ids.add(cid)
                    comments.append(
                        RetrievedComment(
                            comment_id=cid,
                            text=text,
                            author=item.get("username"),
                            like_count=int(item.get("like_count") or 0),
                            published_at=item.get("timestamp"),
                            is_reply=False,
                        )
                    )
                for reply in (item.get("replies") or {}).get("data") or []:
                    if len(comments) >= max_comments:
                        break
                    r_id = str(reply.get("id") or "")
                    r_text = str(reply.get("text") or "").strip()
                    if not r_text or (r_id and r_id in seen_ids):
                        continue
                    if r_id:
                        seen_ids.add(r_id)
                    comments.append(
                        RetrievedComment(
                            comment_id=r_id,
                            text=r_text,
                            author=reply.get("username"),
                            like_count=int(reply.get("like_count") or 0),
                            published_at=reply.get("timestamp"),
                            is_reply=True,
                        )
                    )

            next_target = (data.get("paging") or {}).get("next")

        metadata.retrieval_status = "ok" if comments else "empty"
        return VideoCommentFetchResult(
            metadata=metadata,
            comments=comments,
            total_retrieved=len(comments),
            retrieval_status=metadata.retrieval_status,
        )


# ---------------------------------------------------------------------------
# Comment analysis (Shared Multilingual + Batched DistilBERT Inference)
# ---------------------------------------------------------------------------


def _prepare_comment_for_inference(
    comment: RetrievedComment,
    *,
    max_comment_length: int = 1000,
) -> tuple[str | None, str | None, bool, str, str | None]:
    """
    Detect language and translate non-English comments before English DistilBERT inference.
    Returns: (english_text_or_None, detected_code, translation_performed, status, error_msg)
    """
    from src.language_detection import classify_non_linguistic, detect_language
    from src.translation import TranslationError, translate_to_english

    text = (comment.text or "").strip()
    non_ling = classify_non_linguistic(text)
    if non_ling == "empty":
        return None, None, False, "skipped", "Empty comment text."
    if non_ling == "emoji_only":
        return None, None, False, "skipped", "Emoji-only comment."
    if non_ling == "non_linguistic":
        return None, None, False, "skipped", "Non-linguistic comment (URL/mention/symbols only)."
    if len(text) > max_comment_length:
        text = text[:max_comment_length]

    try:
        detected = detect_language(text)
    except Exception as exc:
        return None, "und", False, "unsupported", f"Language detection failed: {type(exc).__name__}"

    code = detected.language_code
    if code == "en":
        return text, "en", False, "classified", None
    if code == "und":
        return None, "und", False, "unsupported", "Unable to reliably detect comment language."
    if code not in SUPPORTED_LANGUAGES:
        return None, code, False, "unsupported", f"Language '{code}' is not supported."

    try:
        tr = translate_to_english(text, source_language=code, skip_if_english=False)
        if tr.translated_text.strip().casefold() == text.casefold():
            return None, code, False, "translation_failed", "Translation returned unchanged source text."
        return tr.translated_text, code, True, "classified", None
    except TranslationError as exc:
        return None, code, False, "translation_failed", str(exc)
    except Exception as exc:
        return None, code, False, "translation_failed", f"Translation failed: {type(exc).__name__}"


def analyze_comments(
    comments: list[RetrievedComment],
    *,
    max_comment_length: int = 1000,
) -> list[CommentAnalysisResult]:
    """
    Classify retrieved comments via the shared multilingual detection/translation
    pipeline and batched DistilBERT inference, preserving exact input order.
    """
    from src.metrics import calculate_toxicity_score, determine_moderation_action
    from src.predict import predict_comments_batch

    if not comments:
        return []

    prepared: list[tuple[str | None, str | None, bool, str, str | None]] = []
    if len(comments) > 1 and TRANSLATION_CONCURRENCY > 1:
        with ThreadPoolExecutor(max_workers=min(TRANSLATION_CONCURRENCY, len(comments))) as pool:
            prepared = list(
                pool.map(
                    lambda c: _prepare_comment_for_inference(c, max_comment_length=max_comment_length),
                    comments,
                )
            )
    else:
        prepared = [_prepare_comment_for_inference(c, max_comment_length=max_comment_length) for c in comments]

    # Deduplicate identical English/translated texts for inference while preserving counts/order
    valid_indices: list[int] = []
    unique_texts: list[str] = []
    text_to_unique_idx: dict[str, int] = {}
    index_map: dict[int, int] = {}

    for idx, (eng_text, _code, _tr_done, status_val, _err) in enumerate(prepared):
        if eng_text is not None and status_val == "classified":
            valid_indices.append(idx)
            if eng_text not in text_to_unique_idx:
                text_to_unique_idx[eng_text] = len(unique_texts)
                unique_texts.append(eng_text)
            index_map[idx] = text_to_unique_idx[eng_text]

    batch_probs: list[dict[str, float]] = []
    batch_error: str | None = None
    if unique_texts:
        try:
            batch_probs = predict_comments_batch(unique_texts)
        except Exception as exc:
            logger.warning("Batch classification failed (%s): %s", type(exc).__name__, exc)
            batch_error = f"Classification failed: {type(exc).__name__}"

    results: list[CommentAnalysisResult] = []
    for idx, comment in enumerate(comments):
        eng_text, code, tr_done, status_val, err_msg = prepared[idx]
        if eng_text is None or status_val != "classified":
            results.append(
                CommentAnalysisResult(
                    comment=comment,
                    is_toxic=None,
                    toxicity_score=None,
                    categories={},
                    moderation_action="skip" if status_val == "skipped" else status_val,
                    error=err_msg,
                    detected_language_code=code,
                    translated_text=None,
                    translation_performed=False,
                    status=status_val,
                )
            )
            continue

        if batch_error is not None:
            results.append(
                CommentAnalysisResult(
                    comment=comment,
                    is_toxic=None,
                    toxicity_score=None,
                    categories={},
                    moderation_action="unknown",
                    error=batch_error,
                    detected_language_code=code,
                    translated_text=eng_text if tr_done else None,
                    translation_performed=tr_done,
                    status="inference_failed",
                )
            )
            continue

        categories = batch_probs[index_map[idx]]
        score = calculate_toxicity_score(categories)
        action = determine_moderation_action(score)
        results.append(
            CommentAnalysisResult(
                comment=comment,
                is_toxic=score >= 0.5,
                toxicity_score=score,
                categories=categories,
                moderation_action=action,
                error=None,
                detected_language_code=code,
                translated_text=eng_text if tr_done else None,
                translation_performed=tr_done,
                status="classified",
            )
        )
    return results


# ---------------------------------------------------------------------------
# Report builder
# ---------------------------------------------------------------------------

_CATEGORIES = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]


def build_report(
    fetch_result: VideoCommentFetchResult,
    analysis: list[CommentAnalysisResult],
) -> VideoAnalysisReport:
    total_analyzed = sum(1 for r in analysis if r.status == "classified" and r.error is None)
    skipped_count = sum(1 for r in analysis if r.status == "skipped")
    total_failed = sum(1 for r in analysis if not (r.status == "classified" and r.error is None) and r.status != "skipped")
    translation_failures = sum(1 for r in analysis if r.status == "translation_failed")
    unsupported_count = sum(1 for r in analysis if r.status == "unsupported")
    replies_count = sum(1 for r in analysis if r.comment.is_reply)

    toxic_results = [r for r in analysis if r.is_toxic and r.status == "classified" and r.error is None]
    non_toxic_count = total_analyzed - len(toxic_results)
    toxicity_rate = len(toxic_results) / total_analyzed if total_analyzed else 0.0

    category_breakdown: dict[str, int] = {c: 0 for c in _CATEGORIES}
    language_distribution: dict[str, int] = {}
    for r in analysis:
        if r.detected_language_code:
            language_distribution[r.detected_language_code] = (
                language_distribution.get(r.detected_language_code, 0) + 1
            )
        if r.error:
            continue
        for cat in _CATEGORIES:
            if r.categories.get(cat, 0.0) >= 0.5:
                category_breakdown[cat] += 1

    top_toxic = sorted(
        [r for r in analysis if r.is_toxic and r.error is None],
        key=lambda r: r.toxicity_score,
        reverse=True,
    )[:10]

    return VideoAnalysisReport(
        metadata=fetch_result.metadata,
        retrieval_status=fetch_result.retrieval_status,
        total_retrieved=fetch_result.total_retrieved,
        total_analyzed=total_analyzed,
        total_failed=total_failed,
        toxic_count=len(toxic_results),
        non_toxic_count=non_toxic_count,
        toxicity_rate=toxicity_rate,
        category_breakdown=category_breakdown,
        comment_results=analysis,
        top_toxic_comments=top_toxic,
        generated_at=datetime.now(timezone.utc).isoformat(),
        translation_failures=translation_failures,
        unsupported_count=unsupported_count,
        skipped_count=skipped_count,
        replies_count=replies_count,
        language_distribution=language_distribution,
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


class InstagramFeatureDisabledError(RuntimeError):
    """Raised when Instagram comment analysis is temporarily disabled by feature flag."""


def analyze_video_url(
    url: str,
    *,
    youtube_api_key: str | None = None,
    instagram_access_token: str | None = None,
    max_comments: int = 300,
) -> VideoAnalysisReport:
    """
    Validate a URL, detect its platform, retrieve comments via the
    appropriate adapter, and run multilingual + DistilBERT toxicity classification.
    """
    if not isinstance(url, str) or not url.strip():
        raise ValueError("Video URL cannot be empty.")

    url = url.strip()
    platform, media_id = detect_platform(url)

    if platform == "unsupported" or media_id is None:
        raise ValueError(
            "Unsupported or unrecognized URL. Please provide a valid YouTube or Instagram video URL."
        )

    if platform == "youtube":
        api_key = youtube_api_key or os.getenv("YOUTUBE_API_KEY", "")
        if not api_key:
            raise ValueError(
                "YOUTUBE_API_KEY is not configured. Set this environment variable to enable YouTube comment analysis."
            )
        fetcher: CommentFetcher = YouTubeCommentFetcher(api_key)
    elif platform == "instagram":
        if not is_instagram_analysis_enabled():
            raise InstagramFeatureDisabledError(
                "We're working on Instagram comment analysis. "
                "This feature will be available in a future update. "
                "You can continue analyzing YouTube videos in the meantime."
            )
        fetcher = InstagramCommentFetcher(access_token=instagram_access_token)
    else:
        raise ValueError(f"Platform '{platform}' is not currently supported.")

    max_comments = max(1, min(max_comments, 500))
    fetch_result = fetcher.fetch(media_id, url, max_comments=max_comments)

    if fetch_result.retrieval_status == "api_not_available" or not fetch_result.comments:
        return VideoAnalysisReport(
            metadata=fetch_result.metadata,
            retrieval_status=fetch_result.retrieval_status,
            total_retrieved=0,
            total_analyzed=0,
            total_failed=0,
            toxic_count=0,
            non_toxic_count=0,
            toxicity_rate=0.0,
            category_breakdown={c: 0 for c in _CATEGORIES},
            comment_results=[],
            top_toxic_comments=[],
            generated_at=datetime.now(timezone.utc).isoformat(),
        )

    analysis = analyze_comments(fetch_result.comments)
    return build_report(fetch_result, analysis)
