from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

from src.config import SUPPORTED_LANGUAGES

LANGUAGE_ALIASES = {
    # Indian Languages
    "hi": "Hindi",
    "te": "Telugu",
    "ta": "Tamil",
    "kn": "Kannada",
    "ml": "Malayalam",
    "bn": "Bengali",
    "mr": "Marathi",
    "gu": "Gujarati",
    "pa": "Punjabi",
    "or": "Odia",
    "ur": "Urdu",
    "as": "Assamese",
    "ne": "Nepali",
    # International Languages
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "ru": "Russian",
    "ja": "Japanese",
    "ko": "Korean",
    "zh": "Chinese",
    "ar": "Arabic",
    "tr": "Turkish",
    "nl": "Dutch",
    "pl": "Polish",
    "vi": "Vietnamese",
    "th": "Thai",
    "id": "Indonesian",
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


_SUPPORTED_LANGUAGE_CODES = set(SUPPORTED_LANGUAGES)


def _script_languages(text: str) -> set[str]:
    scripts = set()
    for char in text:
        codepoint = ord(char)
        if 0x0900 <= codepoint <= 0x097F:
            scripts.add("devanagari")
        elif 0x0C00 <= codepoint <= 0x0C7F:
            scripts.add("te")
        elif 0x0B80 <= codepoint <= 0x0BFF:
            scripts.add("ta")
        elif 0x0C80 <= codepoint <= 0x0CFF:
            scripts.add("kn")
        elif 0x0D00 <= codepoint <= 0x0D7F:
            scripts.add("ml")
        elif 0x0980 <= codepoint <= 0x09FF:
            scripts.add("bengali_assamese")
        elif 0x0A80 <= codepoint <= 0x0AFF:
            scripts.add("gu")
        elif 0x0A00 <= codepoint <= 0x0A7F:
            scripts.add("pa")
        elif 0x0B00 <= codepoint <= 0x0B7F:
            scripts.add("or")
        elif 0x0600 <= codepoint <= 0x06FF:
            scripts.add("arabic_urdu")
        elif 0x0400 <= codepoint <= 0x04FF:
            scripts.add("cyrillic")
        elif 0x3040 <= codepoint <= 0x30FF:
            scripts.add("ja")
        elif 0xAC00 <= codepoint <= 0xD7AF:
            scripts.add("ko")
        elif 0x4E00 <= codepoint <= 0x9FFF:
            scripts.add("cjk")
        elif 0x0E00 <= codepoint <= 0x0E7F:
            scripts.add("th")
        elif char.isalpha():
            name = unicodedata.name(char, "")
            scripts.add("latin" if "LATIN" in name else "other")
    return scripts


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
        DetectorFactory.seed = 0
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
        if re.search(rf"\b{re.escape(marker)}\b", lowered):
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

    scripts = _script_languages(comment)
    if len(scripts - {"latin"}) > 1 or ("latin" in scripts and len(scripts) > 1):
        return LanguageDetectionResult(
            language_name="Mixed or ambiguous",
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
