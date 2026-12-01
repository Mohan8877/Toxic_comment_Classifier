"""
Video Comment Analysis Service
===============================
Retrieves comments from YouTube (and optionally Instagram) and classifies
them through the existing toxic-comment classification pipeline.

Architecture:
  - Platform adapters are isolated behind a common CommentFetcher interface
    so new platforms can be added without touching analysis logic.
  - The YouTube adapter uses the official YouTube Data API v3.
  - The Instagram adapter is stubbed with a clear capability limitation
    notice because Meta does not provide a public comment-read API for
    third-party applications without an approved app review.
  - No authentication bypass, scraping, or anti-bot circumvention is
    performed anywhere in this module.

Required environment variables (backend .env):
  YOUTUBE_API_KEY=<your YouTube Data API v3 key>
"""

from __future__ import annotations

import logging
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from urllib import error, parse, request as urllib_request
import json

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
    is_toxic: bool
    toxicity_score: float
    categories: dict[str, float]
    moderation_action: str
    error: str | None = None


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


# ---------------------------------------------------------------------------
# Platform detection
# ---------------------------------------------------------------------------

_YOUTUBE_PATTERNS = [
    re.compile(r"(?:youtube\.com/watch\?.*v=|youtu\.be/)([A-Za-z0-9_\-]{11})"),
    re.compile(r"youtube\.com/shorts/([A-Za-z0-9_\-]{11})"),
    re.compile(r"youtube\.com/embed/([A-Za-z0-9_\-]{11})"),
]

_INSTAGRAM_PATTERNS = [
    re.compile(r"instagram\.com/(?:p|reel|tv)/([A-Za-z0-9_\-]+)"),
]


def detect_platform(url: str) -> tuple[str, str | None]:
    """Return (platform_name, media_id) or ('unsupported', None)."""
    if not isinstance(url, str):
        return "unsupported", None
    url = url.strip()

    for pattern in _YOUTUBE_PATTERNS:
        m = pattern.search(url)
        if m:
            return "youtube", m.group(1)

    for pattern in _INSTAGRAM_PATTERNS:
        m = pattern.search(url)
        if m:
            return "instagram", m.group(1)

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


class YouTubeCommentFetcher(CommentFetcher):
    def __init__(self, api_key: str):
        if not api_key or not api_key.strip():
            raise ValueError("YOUTUBE_API_KEY is required for YouTube comment retrieval.")
        self._api_key = api_key.strip()

    def _get(self, path: str, params: dict) -> dict:
        params["key"] = self._api_key
        query_string = parse.urlencode(params)
        url = f"{_YOUTUBE_API_BASE}/{path}?{query_string}"
        req = urllib_request.Request(url, headers={"Accept": "application/json"})
        try:
            with urllib_request.urlopen(req, timeout=15) as response:
                return json.loads(response.read().decode("utf-8"))
        except error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8")[:500]
            except Exception:
                pass
            raise RuntimeError(f"YouTube API returned HTTP {exc.code}.") from exc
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
        except Exception as exc:
            logger.warning("Video metadata fetch failed: %s", exc)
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
        page_token: str | None = None
        max_pages = max(1, min(50, (max_comments // 100) + 1))

        for page_num in range(max_pages):
            if len(comments) >= max_comments:
                break
            params: dict[str, Any] = {
                "part": "snippet",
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
                # Comments disabled check
                if "403" in error_msg or "disabled" in error_msg.lower():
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
                top = item.get("snippet", {}).get("topLevelComment", {})
                snippet = top.get("snippet", {})
                text = (snippet.get("textOriginal") or snippet.get("textDisplay") or "").strip()
                if not text:
                    continue
                comments.append(
                    RetrievedComment(
                        comment_id=top.get("id", ""),
                        text=text,
                        author=snippet.get("authorDisplayName"),
                        like_count=int(snippet.get("likeCount", 0)),
                        published_at=snippet.get("publishedAt"),
                    )
                )

            page_token = data.get("nextPageToken")
            if not page_token:
                break
            if page_num < max_pages - 1:
                time.sleep(0.1)  # Polite pacing; stay well under quota

        metadata.retrieval_status = "ok" if comments else "empty"
        return VideoCommentFetchResult(
            metadata=metadata,
            comments=comments,
            total_retrieved=len(comments),
            retrieval_status=metadata.retrieval_status,
        )


# ---------------------------------------------------------------------------
# Instagram fetcher — capability-limited adapter
# ---------------------------------------------------------------------------


class InstagramCommentFetcher(CommentFetcher):
    """
    Instagram does not provide a public comment-read API accessible to
    third-party applications without an approved Meta App Review for the
    'instagram_manage_comments' permission, which requires business
    verification and content-moderation use-case approval.

    This adapter raises a clear, honest error rather than attempting
    scraping, which would violate Instagram's Terms of Service and
    potentially expose users to legal risk.
    """

    def fetch(self, media_id: str, url: str, max_comments: int = 500) -> VideoCommentFetchResult:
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
                "'instagram_manage_comments' permission. This feature is not available without "
                "that authorization. Configure your Meta App credentials in the environment "
                "variables to enable this feature."
            ),
            retrieval_status="api_not_available",
        )


# ---------------------------------------------------------------------------
# Comment analysis
# ---------------------------------------------------------------------------


def analyze_comments(
    comments: list[RetrievedComment],
    *,
    max_comment_length: int = 1000,
) -> list[CommentAnalysisResult]:
    """Classify each comment using the existing ML pipeline."""
    from src.predict import predict_comment
    from src.metrics import calculate_toxicity_score, determine_moderation_action

    results: list[CommentAnalysisResult] = []
    for comment in comments:
        text = comment.text.strip()
        if not text:
            results.append(
                CommentAnalysisResult(
                    comment=comment,
                    is_toxic=False,
                    toxicity_score=0.0,
                    categories={},
                    moderation_action="skip",
                    error="Empty comment text.",
                )
            )
            continue
        # Truncate very long comments for efficiency (model max is 512 tokens)
        if len(text) > max_comment_length:
            text = text[:max_comment_length]

        try:
            categories = predict_comment(text)
            score = calculate_toxicity_score(categories)
            action = determine_moderation_action(score)
            results.append(
                CommentAnalysisResult(
                    comment=comment,
                    is_toxic=score >= 0.5,
                    toxicity_score=score,
                    categories=categories,
                    moderation_action=action,
                )
            )
        except Exception as exc:
            logger.warning("Comment classification failed (%s): %s", type(exc).__name__, exc)
            results.append(
                CommentAnalysisResult(
                    comment=comment,
                    is_toxic=False,
                    toxicity_score=0.0,
                    categories={},
                    moderation_action="unknown",
                    error=f"Classification failed: {type(exc).__name__}",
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
    total_analyzed = sum(1 for r in analysis if r.error is None)
    total_failed = sum(1 for r in analysis if r.error is not None)
    toxic_results = [r for r in analysis if r.is_toxic and r.error is None]
    non_toxic_count = total_analyzed - len(toxic_results)
    toxicity_rate = len(toxic_results) / total_analyzed if total_analyzed else 0.0

    category_breakdown: dict[str, int] = {c: 0 for c in _CATEGORIES}
    for r in analysis:
        if r.error:
            continue
        for cat in _CATEGORIES:
            if r.categories.get(cat, 0.0) >= 0.5:
                category_breakdown[cat] += 1

    # Top 10 most toxic comments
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
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def analyze_video_url(
    url: str,
    *,
    youtube_api_key: str | None = None,
    max_comments: int = 300,
) -> VideoAnalysisReport:
    """
    Validate a URL, detect its platform, retrieve comments via the
    appropriate adapter, and run toxicity classification.

    Raises:
        ValueError: for invalid, unsupported, or malformed URLs.
        RuntimeError: for API failures that cannot be recovered.
    """
    import os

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
        fetcher = InstagramCommentFetcher()
    else:
        raise ValueError(f"Platform '{platform}' is not currently supported.")

    max_comments = max(1, min(max_comments, 500))
    fetch_result = fetcher.fetch(media_id, url, max_comments=max_comments)

    if fetch_result.retrieval_status == "api_not_available":
        # Return a report with the limitation explanation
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

    if not fetch_result.comments:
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
