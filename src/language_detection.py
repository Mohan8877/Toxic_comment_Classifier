from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

LANGUAGE_ALIASES = {
    "en": "English",
    "hi": "Hindi",
    "te": "Telugu",
    "ta": "Tamil",
    "kn": "Kannada",
    "ml": "Malayalam",
    "bn": "Bengali",
    "es": "Spanish",
    "fr": "French",
    "und": "Unknown",
}


@dataclass(frozen=True)
class LanguageDetectionResult:
    language_name: str
    language_code: str
    confidence: float | None
    is_supported: bool

    @property
    def is_english(self) -> bool:
        return self.language_code == "en"

    def as_dict(self) -> dict[str, Any]:
        return {
            "detected_language": self.language_name,
            "detected_language_code": self.language_code,
            "language_confidence": self.confidence,
            "is_supported": self.is_supported,
        }


_SUPPORTED_LANGUAGE_CODES = set(LANGUAGE_ALIASES) - {"und"}


def _normalize_comment(text: str) -> str:
    if text is None:
        raise TypeError("Comment must be a string.")
    if not isinstance(text, str):
        raise TypeError("Comment must be a string.")
    normalized = text.strip()
    if not normalized:
        raise ValueError("Comment text cannot be empty.")
    return normalized


def _detect_with_langdetect(text: str) -> tuple[str, float | None] | None:
    try:
        from langdetect import DetectorFactory, detect, detect_langs
    except Exception:
        return None

    try:
        DetectorFactory.seed = lambda seed: None  # type: ignore[attr-defined]
    except Exception:
        pass

    try:
        detected = detect_langs(text)
        if detected:
            best = detected[0]
            code = str(best.lang)
            prob = float(best.prob)
            return code, prob
    except Exception:
        pass

    try:
        code = detect(text)
        return str(code), None
    except Exception:
        return None


def _heuristic_language_scores(text: str) -> dict[str, float]:
    lowered = text.lower()
    scores: dict[str, float] = {code: 0.0 for code in _SUPPORTED_LANGUAGE_CODES}

    english_markers = [
        "the", "this", "that", "and", "for", "with", "you", "are", "is", "was",
        "have", "has", "not", "but", "from", "your", "they", "them", "people",
        "because", "about", "there", "their", "what", "when", "where", "why",
    ]
    for marker in english_markers:
        if marker in lowered:
            scores["en"] += 1.0

    hindi_markers = [
        "मैं", "मैंने", "यह", "है", "हैं", "क्यों", "तुम", "आप", "अच्छा", "बुरा", "कहता",
        "बहुत", "करना", "हिन्दी", "नहीं", "आज", "सोचा",
    ]
    for marker in hindi_markers:
        if marker in lowered:
            scores["hi"] += 1.0

    telugu_markers = [
        "నేను", "మీ", "ఇది", "అది", "కాదు", "చం", "చేయడం", "పని", "నాకు", "అందరూ",
        "వచ్చిన", "తెలుగు", "అయ్యాడు", "మరియు",
    ]
    for marker in telugu_markers:
        if marker in lowered:
            scores["te"] += 1.0

    tamil_markers = [
        "நான்", "இது", "அது", "நீங்கள்", "மிக", "சொல்ல", "தமிழ்", "ஒன்றை", "என்",
        "நல்ல", "கெட்ட", "போன்ற", "சிறந்த",
    ]
    for marker in tamil_markers:
        if marker in lowered:
            scores["ta"] += 1.0

    kannada_markers = [
        "ನಾನು", "ಇದು", "ಅದು", "ನೀವು", "ನಿಮ್ಮ", "ಮಾಡು", "ಕನ್ನಡ", "ಹಾಗೆ", "ಸರಿ",
        "ಕೆಟ್ಟ", "ಒಳ್ಳೆಯ", "ಮظ", "ಮತ್ತು",
    ]
    for marker in kannada_markers:
        if marker in lowered:
            scores["kn"] += 1.0

    malayalam_markers = [
        "ഞാൻ", "ഇത്", "അത്", "നിങ്ങൾ", "മലയാളം", "ചെയ്യുക", "നല്ല", "കേട്ടത്",
        "പോലെ", "അതും", "പറത്ത", "കണ്ടത്",
    ]
    for marker in malayalam_markers:
        if marker in lowered:
            scores["ml"] += 1.0

    bengali_markers = [
        "আমি", "এটা", "ওটা", "আপনি", "বাংলা", "ভালো", "খারাপ", "করে", "হয়েছে",
        "চাই", "কেন", "আমি", "আমার",
    ]
    for marker in bengali_markers:
        if marker in lowered:
            scores["bn"] += 1.0

    spanish_markers = [
        "el", "la", "los", "las", "que", "por", "para", "como", "pero", "porque",
        "espa\u00f1ol", "muy", "buen", "malo", "persona",
    ]
    for marker in spanish_markers:
        if marker in lowered:
            scores["es"] += 1.0

    french_markers = [
        "le", "la", "les", "et", "pour", "avec", "bonjour", "fran\u00e7ais",
        "personne", "tr\u00e8s", "mauvais", "bien", "parceque",
    ]
    for marker in french_markers:
        if marker in lowered:
            scores["fr"] += 1.0

    return scores


def _heuristic_detect_language(text: str) -> tuple[str, float | None]:
    scores = _heuristic_language_scores(text)
    best_code = max(scores, key=scores.get)
    best_score = scores[best_code]

    if best_score <= 0:
        return "und", 0.0

    total = sum(scores.values())
    confidence = round(best_score / total, 4) if total else 0.0
    if confidence > 1.0:
        confidence = 1.0
    return best_code, confidence


def detect_language(text: str) -> LanguageDetectionResult:
    comment = _normalize_comment(text)
    if len(comment) < 2:
        return LanguageDetectionResult(
            language_name="Unknown",
            language_code="und",
            confidence=0.0,
            is_supported=False,
        )

    detected = _detect_with_langdetect(comment)
    if detected is not None:
        code, confidence = detected
        code = code.lower().strip()
        code = code.split("-")[0]
        if code not in LANGUAGE_ALIASES:
            code = "und"
        name = LANGUAGE_ALIASES.get(code, "Unknown")
        return LanguageDetectionResult(
            language_name=name,
            language_code=code,
            confidence=confidence,
            is_supported=code in _SUPPORTED_LANGUAGE_CODES,
        )

    code, confidence = _heuristic_detect_language(comment)
    name = LANGUAGE_ALIASES.get(code, "Unknown")
    return LanguageDetectionResult(
        language_name=name,
        language_code=code,
        confidence=confidence,
        is_supported=code in _SUPPORTED_LANGUAGE_CODES,
    )


def is_english_comment(text: str) -> bool:
    return detect_language(text).language_code == "en"
