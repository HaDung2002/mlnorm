"""Tests for mlnorm.lang_detect — automatic language detection."""

from __future__ import annotations

import importlib.util
from unittest.mock import MagicMock, patch

import pytest

from mlnorm.lang_detect import (
    _CODESWITCHING_PAIRS,
    _LANGDETECT_TO_MLNORM,
    _detect_codeswitching,
    detect_language,
    detect_language_full,
    LanguageDetection,
)


#: detect_language*() imports the real package, and the patches below replace
#: functions inside it; the code-switching rules and mappings need neither.
needs_langdetect = pytest.mark.skipif(
    importlib.util.find_spec("langdetect") is None,
    reason="needs langdetect: pip install 'mlnorm-kit[auto]'",
)


# ---------------------------------------------------------------------------
# Helpers: fake langdetect result objects
# ---------------------------------------------------------------------------

def _fake_result(lang: str, prob: float):
    """Create a mock langdetect result."""
    r = MagicMock()
    r.lang = lang
    r.prob = prob
    return r


# ---------------------------------------------------------------------------
# _detect_codeswitching
# ---------------------------------------------------------------------------

class TestDetectCodeswitching:
    def test_iden_detected(self):
        results = [_fake_result("id", 0.5), _fake_result("en", 0.4)]
        assert _detect_codeswitching(results) == "iden"

    def test_trde_detected(self):
        results = [_fake_result("tr", 0.6), _fake_result("de", 0.3)]
        assert _detect_codeswitching(results) == "trde"

    def test_no_codeswitching_single_lang(self):
        results = [_fake_result("en", 0.95)]
        assert _detect_codeswitching(results) is None

    def test_no_codeswitching_below_component_floor(self):
        # One component below min_component_prob (0.1)
        results = [_fake_result("id", 0.8), _fake_result("en", 0.05)]
        assert _detect_codeswitching(results) is None

    def test_no_codeswitching_below_combined_threshold(self):
        # Both components above floor (0.1) but combined < threshold (0.3)
        results = [_fake_result("id", 0.12), _fake_result("en", 0.11)]
        assert _detect_codeswitching(results, threshold=0.3) is None

    def test_codeswitching_respects_custom_threshold(self):
        # Combined 0.4 passes threshold 0.3 but fails threshold 0.5
        results = [_fake_result("id", 0.25), _fake_result("en", 0.15)]
        assert _detect_codeswitching(results, threshold=0.3) == "iden"
        assert _detect_codeswitching(results, threshold=0.5) is None


# ---------------------------------------------------------------------------
# detect_language — mocked langdetect
# ---------------------------------------------------------------------------

@needs_langdetect
class TestDetectLanguage:
    @patch("langdetect.detect_langs")
    @patch("mlnorm.lang_detect._check_langdetect", return_value=True)
    def test_english(self, _check, mock_detect):
        mock_detect.return_value = [_fake_result("en", 0.99)]
        assert detect_language("hello world") == "en"

    @patch("langdetect.detect_langs")
    @patch("mlnorm.lang_detect._check_langdetect", return_value=True)
    def test_vietnamese(self, _check, mock_detect):
        mock_detect.return_value = [_fake_result("vi", 0.85)]
        assert detect_language("xin chào thế giới") == "vi"

    @patch("langdetect.detect_langs")
    @patch("mlnorm.lang_detect._check_langdetect", return_value=True)
    def test_codeswitching_iden(self, _check, mock_detect):
        mock_detect.return_value = [
            _fake_result("id", 0.5),
            _fake_result("en", 0.4),
        ]
        assert detect_language("aku mau go somewhere") == "iden"

    @patch("langdetect.detect_langs")
    @patch("mlnorm.lang_detect._check_langdetect", return_value=True)
    def test_low_confidence_raises(self, _check, mock_detect):
        mock_detect.return_value = [_fake_result("en", 0.1)]
        with pytest.raises(ValueError, match="confidence too low"):
            detect_language("x", threshold=0.3)

    @patch("langdetect.detect_langs")
    @patch("mlnorm.lang_detect._check_langdetect", return_value=True)
    def test_unsupported_language(self, _check, mock_detect):
        mock_detect.return_value = [_fake_result("zh", 0.99)]
        with pytest.raises(ValueError, match="not supported"):
            detect_language("你好世界")

    def test_empty_text_raises(self):
        with pytest.raises(ValueError, match="empty text"):
            detect_language("")

    def test_whitespace_only_raises(self):
        with pytest.raises(ValueError, match="empty text"):
            detect_language("   ")

    @patch("langdetect.detect_langs")
    @patch("mlnorm.lang_detect._check_langdetect", return_value=True)
    def test_custom_threshold(self, _check, mock_detect):
        mock_detect.return_value = [_fake_result("en", 0.5)]
        # Should pass with threshold=0.4
        assert detect_language("hello", threshold=0.4) == "en"
        # Should fail with threshold=0.6
        with pytest.raises(ValueError, match="confidence too low"):
            detect_language("hello", threshold=0.6)

    @patch("langdetect.detect_langs")
    @patch("mlnorm.lang_detect._check_langdetect", return_value=True)
    def test_on_uncertain_fallback(self, _check, mock_detect):
        mock_detect.return_value = [_fake_result("en", 0.1)]
        result = detect_language(
            "x", threshold=0.3, on_uncertain="fallback", fallback_lang="en",
        )
        assert result == "en"

    @patch("langdetect.detect_langs")
    @patch("mlnorm.lang_detect._check_langdetect", return_value=True)
    def test_on_uncertain_fallback_requires_lang(self, _check, mock_detect):
        mock_detect.return_value = [_fake_result("en", 0.1)]
        with pytest.raises(ValueError, match="fallback_lang"):
            detect_language("x", threshold=0.3, on_uncertain="fallback")

    @patch("langdetect.detect_langs")
    @patch("mlnorm.lang_detect._check_langdetect", return_value=True)
    def test_on_uncertain_best_effort(self, _check, mock_detect):
        mock_detect.return_value = [_fake_result("en", 0.1)]
        result = detect_language("x", threshold=0.3, on_uncertain="best_effort")
        assert result == "en"


# ---------------------------------------------------------------------------
# detect_language_full — structured result
# ---------------------------------------------------------------------------

@needs_langdetect
class TestDetectLanguageFull:
    @patch("langdetect.detect_langs")
    @patch("mlnorm.lang_detect._check_langdetect", return_value=True)
    def test_confident_detection(self, _check, mock_detect):
        mock_detect.return_value = [_fake_result("en", 0.95)]
        det = detect_language_full("hello world")
        assert det.lang == "en"
        assert det.confidence == 0.95
        assert det.uncertain is False

    @patch("langdetect.detect_langs")
    @patch("mlnorm.lang_detect._check_langdetect", return_value=True)
    def test_uncertain_detection(self, _check, mock_detect):
        mock_detect.return_value = [_fake_result("en", 0.15)]
        det = detect_language_full("x", threshold=0.3)
        assert det.lang == "en"
        assert det.uncertain is True

    @patch("langdetect.detect_langs")
    @patch("mlnorm.lang_detect._check_langdetect", return_value=True)
    def test_codeswitching_detection(self, _check, mock_detect):
        mock_detect.return_value = [
            _fake_result("id", 0.5),
            _fake_result("en", 0.4),
        ]
        det = detect_language_full("aku mau go")
        assert det.lang == "iden"
        assert det.confidence == pytest.approx(0.9)
        assert det.uncertain is False

    @patch("langdetect.detect_langs")
    @patch("mlnorm.lang_detect._check_langdetect", return_value=True)
    def test_alternatives_populated(self, _check, mock_detect):
        mock_detect.return_value = [
            _fake_result("en", 0.6),
            _fake_result("de", 0.3),
        ]
        det = detect_language_full("hello welt")
        assert len(det.alternatives) == 2
        assert det.alternatives[0] == ("en", 0.6)
        assert det.alternatives[1] == ("de", 0.3)


# ---------------------------------------------------------------------------
# Mapping coverage
# ---------------------------------------------------------------------------

class TestMappings:
    def test_all_codeswitching_components_in_map(self):
        """Both components of each code-switching pair must be in the lang map."""
        for cs_code, (lang_a, lang_b) in _CODESWITCHING_PAIRS.items():
            assert lang_a in _LANGDETECT_TO_MLNORM, f"{lang_a} missing for {cs_code}"
            assert lang_b in _LANGDETECT_TO_MLNORM, f"{lang_b} missing for {cs_code}"
