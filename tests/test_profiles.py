"""Tests for language profiles and registry."""

import pytest
from mlnorm.profiles import get_profile, SUPPORTED_LANGUAGES, LangProfile


class TestProfiles:
    def test_all_supported_languages_load(self):
        for lang in SUPPORTED_LANGUAGES:
            profile = get_profile(lang)
            assert isinstance(profile, LangProfile)
            assert profile.lang == lang

    def test_unsupported_language_raises(self):
        with pytest.raises(ValueError, match="Unsupported language"):
            get_profile("xx")

    def test_english_profile(self):
        p = get_profile("en")
        assert p.lowercase is True
        assert p.beams == 16
        assert p.postprocess == "alnum"
        assert p.uses_spaces is True

    def test_danish_uses_none_postprocessor(self):
        p = get_profile("da")
        assert p.postprocess == "none"

    def test_turkish_has_2_beams(self):
        p = get_profile("tr")
        assert p.beams == 2

    def test_thai_is_spaceless(self):
        p = get_profile("th")
        assert p.uses_spaces is False
        assert p.tokenizer == "thai_newmm"

    def test_japanese_is_spaceless(self):
        p = get_profile("ja")
        assert p.uses_spaces is False
        assert p.tokenizer == "ja_sudachi"

    def test_korean_uses_spaces(self):
        p = get_profile("ko")
        assert p.uses_spaces is True
        assert p.tokenizer == "ko_eojeol"

    def test_bias_override(self):
        p = get_profile("en", bias=2.0)
        assert p.bias == 2.0
        assert p.lang == "en"

    def test_casing_override(self):
        p = get_profile("en", casing="restore")
        assert p.casing == "restore"

    def test_invalid_casing_raises(self):
        with pytest.raises(ValueError, match="casing must be"):
            get_profile("en", casing="invalid")

    def test_seventeen_languages(self):
        assert len(SUPPORTED_LANGUAGES) == 17

    def test_orig_models_have_hf_repo(self):
        """ORIG languages point to real HuggingFace repos."""
        orig_langs = ["en", "es", "hr", "da", "de", "it", "nl", "sl", "sr", "tr", "iden", "trde"]
        for lang in orig_langs:
            model = get_profile(lang).model
            assert model is not None
            assert model.startswith("ufal/byt5-small-multilexnorm2021-")
            assert model.endswith(f"-{lang}")

    def test_mlnpp_models_are_published(self):
        """MLN++ languages have model checkpoints on HuggingFace."""
        mlnpp_langs = ["id", "vi", "ja", "ko", "th"]
        for lang in mlnpp_langs:
            model = get_profile(lang).model
            assert model is not None, f"{lang} should have a model"
            assert f"ufal-{lang}" in model, f"{lang} model should contain 'ufal-{lang}'"
