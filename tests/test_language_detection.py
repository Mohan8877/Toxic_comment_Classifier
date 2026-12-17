from src.language_detection import detect_language


def test_detect_english_language():
    result = detect_language("This is a positive message about teamwork.")
    assert result.language_code == "en"
    assert result.language_name == "English"


def test_detect_hindi_language():
    result = detect_language("यह एक बहुत अच्छा संदेश है और मैं खुश हूँ।")
    assert result.language_code == "hi"
    assert result.language_name == "Hindi"


def test_detect_telugu_language():
    result = detect_language("నేను మీకు మంచి మాటలు చెప్పాలి, మీరు చాలా విశ్వాసంగా ఉన్నారు.")
    assert result.language_code == "te"
    assert result.language_name == "Telugu"


def test_detect_tamil_language():
    result = detect_language("நான் மிகவும் மகிழ்ச்சியாக இருக்கிறேன், இது மிகவும் நல்லது.")
    assert result.language_code == "ta"
    assert result.language_name == "Tamil"


def test_short_text_is_unknown():
    result = detect_language("hi")
    assert result.language_code == "und"
    assert result.is_supported is False


def test_empty_text_raises():
    try:
        detect_language("   ")
        assert False, "Expected ValueError for empty comment"
    except ValueError:
        pass


def test_code_mixed_text_is_reported_as_ambiguous():
    result = detect_language("This is a test and मैं यहाँ हूँ")
    assert result.language_code == "und"
    assert result.is_supported is False


def test_latin_and_unsupported_script_is_not_assumed_to_be_english():
    result = detect_language("This looks English こんにちは")
    assert result.language_code == "und"
    assert result.is_supported is False
