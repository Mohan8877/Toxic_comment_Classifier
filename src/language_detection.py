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


_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_MENTION_RE = re.compile(r"@[A-Za-z0-9_.\-]+")
_REPEATED_CHAR_RE = re.compile(r"(.)\1{2,}")

_ENGLISH_SLANG_AND_SHORT_WORDS = {
    "lol", "lmao", "rofl", "omg", "wtf", "wth", "af", "bro", "bruh", "fr", "ngl",
    "imo", "imho", "tbh", "idk", "smh", "goat", "mid", "fire", "lit", "cringe",
    "based", "ratio", "cap", "nocap", "sus", "gg", "rip", "w", "l", "nice", "good",
    "great", "bad", "trash", "garbage", "love", "hate", "awesome", "amazing",
    "terrible", "stupid", "idiot", "dumb", "fake", "scam", "spam", "wow", "yes",
    "no", "ok", "okay", "thanks", "thank", "pls", "please", "sorry", "haha",
    "hahaha", "hehe", "xd", "facts", "true", "real", "same", "mood", "slay",
    "toxic", "dead", "vibe", "vibes", "classic", "legend", "respect", "underrated",
    "overrated", "first", "second", "third", "best", "worst", "cool", "sad",
    "happy", "funny", "boring", "annoying", "awful", "horrible", "fantastic",
    "perfect", "brilliant", "useful", "helpful", "useless", "pathetic", "loser",
    "clown", "shut", "up", "hi", "hello", "hey", "bye", "bgm", "edit", "song",
    "video", "channel", "content", "subscribe", "subscribed", "like", "liked",
    "this", "that", "it", "you", "your", "me", "my", "we", "they", "is", "are",
    "was", "so", "very", "too", "not", "just", "really", "actually", "literally",
    "ever", "never", "always", "here", "there", "now", "why", "what", "who",
    "how", "when", "where", "man", "dude", "guys", "sir", "madam", "king", "queen",
}

_ROMANIZED_HINDI_MARKERS = {
    "bhai", "yaar", "kya", "nahi", "nhi", "haan", "han", "acha", "accha", "achha",
    "bakwas", "bekar", "mast", "bahut", "bhot", "karo", "chutiya", "madarchod",
    "behenchod", "gaandu", "harami", "kutta", "kamina", "pagal", "bewakoof",
    "chup", "saala", "sala", "bc", "mc", "bkl", "hai", "hain", "tha", "thi",
    "kaise", "kaisa", "kyu", "kyun", "mera", "tera", "tum", "aap", "hum",
    "bohot", "badhiya", "badiya", "ekdum", "shukriya", "dhanyawad", "namaste",
}


def _extract_linguistic_text(text: str) -> str:
    """Strip URLs, @mentions, # symbols, and excessive repeats for language detection."""
    cleaned = _URL_RE.sub(" ", text)
    cleaned = _MENTION_RE.sub(" ", cleaned)
    cleaned = cleaned.replace("#", " ")
    # Keep alphabetic characters and whitespace; replace emojis/symbols/digits with spaces
    chars = [ch if (ch.isalpha() or ch.isspace() or ch in {"'", "’", "-"}) else " " for ch in cleaned]
    collapsed = " ".join("".join(chars).split())
    return _REPEATED_CHAR_RE.sub(r"\1\1", collapsed).strip()


def classify_non_linguistic(text: str) -> str | None:
    """Return 'empty', 'emoji_only', or 'non_linguistic' when text has no linguistic words."""
    if not isinstance(text, str) or not text.strip():
        return "empty"
    ling = _extract_linguistic_text(text)
    if any(ch.isalpha() for ch in ling):
        return None
    has_emoji_or_symbol = any(
        unicodedata.category(ch).startswith(("So", "Sk")) or ord(ch) >= 0x1F300
        for ch in text
    )
    return "emoji_only" if has_emoji_or_symbol else "non_linguistic"


def _script_counts(text: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for char in text:
        codepoint = ord(char)
        key = None
        if 0x0900 <= codepoint <= 0x097F:
            key = "devanagari"
        elif 0x0C00 <= codepoint <= 0x0C7F:
            key = "te"
        elif 0x0B80 <= codepoint <= 0x0BFF:
            key = "ta"
        elif 0x0C80 <= codepoint <= 0x0CFF:
            key = "kn"
        elif 0x0D00 <= codepoint <= 0x0D7F:
            key = "ml"
        elif 0x0980 <= codepoint <= 0x09FF:
            key = "bengali_assamese"
        elif 0x0A80 <= codepoint <= 0x0AFF:
            key = "gu"
        elif 0x0A00 <= codepoint <= 0x0A7F:
            key = "pa"
        elif 0x0B00 <= codepoint <= 0x0B7F:
            key = "or"
        elif 0x0600 <= codepoint <= 0x06FF:
            key = "arabic_urdu"
        elif 0x0400 <= codepoint <= 0x04FF:
            key = "cyrillic"
        elif 0x3040 <= codepoint <= 0x30FF:
            key = "ja"
        elif 0xAC00 <= codepoint <= 0xD7AF:
            key = "ko"
        elif 0x4E00 <= codepoint <= 0x9FFF:
            key = "cjk"
        elif 0x0E00 <= codepoint <= 0x0E7F:
            key = "th"
        elif char.isalpha():
            name = unicodedata.name(char, "")
            key = "latin" if "LATIN" in name else "other"
        if key:
            counts[key] = counts.get(key, 0) + 1
    return counts


def _script_languages(text: str) -> set[str]:
    return set(_script_counts(text).keys())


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
    ling = _extract_linguistic_text(comment)
    if not ling:
        return LanguageDetectionResult(
            language_name="Unknown",
            language_code="und",
            confidence=0.0,
            is_supported=False,
        )

    counts = _script_counts(ling)
    total_alpha = sum(counts.values())
    if not counts or total_alpha == 0:
        return LanguageDetectionResult(
            language_name="Unknown",
            language_code="und",
            confidence=0.0,
            is_supported=False,
        )

    non_latin = {k: v for k, v in counts.items() if k != "latin"}
    latin_count = counts.get("latin", 0)
    # Mixed-script text with substantial Latin and non-Latin content is ambiguous
    if non_latin:
        dom_script, dom_count = max(non_latin.items(), key=lambda kv: kv[1])
        if (len(non_latin) > 1 and dom_count / total_alpha < 0.6) or (latin_count >= 10 and dom_count >= 4):
            return LanguageDetectionResult(
                language_name="Mixed or ambiguous",
                language_code="und",
                confidence=0.0,
                is_supported=False,
            )
        direct_script_map = {
            "te": "te",
            "ta": "ta",
            "kn": "kn",
            "ml": "ml",
            "gu": "gu",
            "pa": "pa",
            "or": "or",
            "ja": "ja",
            "ko": "ko",
            "cjk": "zh",
            "th": "th",
            "cyrillic": "ru",
        }
        if dom_script in direct_script_map and (dom_count >= 2 or dom_count / total_alpha >= 0.4):
            code = direct_script_map[dom_script]
            return LanguageDetectionResult(
                language_name=LANGUAGE_ALIASES.get(code, "Unknown"),
                language_code=code,
                confidence=round(min(0.99, dom_count / total_alpha + 0.1), 4),
                is_supported=code in _SUPPORTED_LANGUAGE_CODES,
            )
        # For Devanagari (hi/mr/ne), Bengali/Assamese (bn/as), or Arabic/Urdu (ar/ur), run langdetect on linguistic text
        detected_non_latin = _detect_with_langdetect(ling)
        if detected_non_latin is not None:
            code, conf = detected_non_latin
            code = code.lower().strip().split("-")[0]
            if code in LANGUAGE_ALIASES:
                return LanguageDetectionResult(
                    language_name=LANGUAGE_ALIASES[code],
                    language_code=code,
                    confidence=conf,
                    is_supported=code in _SUPPORTED_LANGUAGE_CODES,
                )
        fallback_map = {"devanagari": "hi", "bengali_assamese": "bn", "arabic_urdu": "ar"}
        if dom_script in fallback_map:
            code = fallback_map[dom_script]
            return LanguageDetectionResult(
                language_name=LANGUAGE_ALIASES[code],
                language_code=code,
                confidence=0.7,
                is_supported=code in _SUPPORTED_LANGUAGE_CODES,
            )

    if len(ling) < 3:
        return LanguageDetectionResult(
            language_name="Unknown",
            language_code="und",
            confidence=0.0,
            is_supported=False,
        )

    # Pure Latin script handling: short English, slang, Romanized Hindi, and standard langdetect
    words = [w.strip("'-").lower() for w in ling.split() if w.strip("'-")]
    if words:
        en_hits = sum(1 for w in words if w in _ENGLISH_SLANG_AND_SHORT_WORDS)
        hi_rom_hits = sum(1 for w in words if w in _ROMANIZED_HINDI_MARKERS)
        if hi_rom_hits >= 2 or (hi_rom_hits >= 1 and en_hits == 0 and len(words) <= 5):
            if en_hits >= 2 and en_hits > hi_rom_hits:
                return LanguageDetectionResult("English", "en", 0.8, "en" in _SUPPORTED_LANGUAGE_CODES)
            return LanguageDetectionResult("Hindi", "hi", 0.75, "hi" in _SUPPORTED_LANGUAGE_CODES)
        if en_hits >= 1 and (en_hits / len(words) >= 0.5 or len(words) <= 4 and hi_rom_hits == 0):
            has_non_ascii_latin = any(ord(ch) > 127 for ch in ling)
            if not has_non_ascii_latin:
                return LanguageDetectionResult("English", "en", 0.85, "en" in _SUPPORTED_LANGUAGE_CODES)

    if len(ling) < 2:
        return LanguageDetectionResult(
            language_name="Unknown",
            language_code="und",
            confidence=0.0,
            is_supported=False,
        )

    detected = _detect_with_langdetect(ling)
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

    code, confidence = _heuristic_detect_language(ling)
    name = LANGUAGE_ALIASES.get(code, "Unknown")
    return LanguageDetectionResult(
        language_name=name,
        language_code=code,
        confidence=confidence,
        is_supported=code in _SUPPORTED_LANGUAGE_CODES,
    )


def is_english_comment(text: str) -> bool:
    return detect_language(text).language_code == "en"
