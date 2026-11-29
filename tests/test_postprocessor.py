"""Tests for the postprocessor (§2.3), cleanup rules (Idea 6), confidence triage (Idea 8),
and edit-distance safety net (Idea 2)."""

import pytest
from mlnorm.postprocessor import (
    AlnumPostprocessor,
    CleanupRules,
    ConfidenceTriage,
    NonePostprocessor,
    edit_ratio,
    get_postprocessor,
)


class TestAlnumPostprocessor:
    def setup_method(self):
        self.pp = AlnumPostprocessor(bias=1.0)

    def test_multi_digit_number_passthrough(self):
        result = self.pp("2021", [("twenty twenty one", 0.9), ("2021", 0.1)])
        assert result == "2021"

    def test_single_digit_not_passthrough(self):
        result = self.pp("1", [("one", 0.9), ("1", 0.1)])
        assert result == "one"

    def test_non_alnum_passthrough(self):
        result = self.pp("#hashtag", [("hashtag", 0.9), ("#hashtag", 0.1)])
        assert result == "#hashtag"

    def test_url_passthrough(self):
        result = self.pp("http://x.com", [("link", 0.9), ("http://x.com", 0.1)])
        assert result == "http://x.com"

    def test_emoticon_passthrough(self):
        result = self.pp("=))", [("happy", 0.9), ("=))", 0.1)])
        assert result == "=))"

    def test_normal_word(self):
        result = self.pp("u", [("you", 0.9), ("u", 0.1)])
        assert result == "you"

    def test_apostrophe_word_is_target(self):
        # "don't" with apostrophe stripped is "dont" which is alnum
        result = self.pp("dont", [("don't", 0.9), ("dont", 0.1)])
        assert result == "don't"

    def test_bias_conservative(self):
        pp = AlnumPostprocessor(bias=10.0)
        # Without bias, "you" wins. With high bias, "u" (copy) should win.
        result = pp("u", [("you", 0.5), ("u", 0.1)])
        assert result == "u"

    def test_bias_aggressive(self):
        pp = AlnumPostprocessor(bias=0.01)
        result = pp("u", [("you", 0.5), ("u", 0.6)])
        assert result == "you"

    def test_bias_conservative_negative_scores(self):
        """bias > 1 should favour identity even with negative UFAL scores."""
        pp = AlnumPostprocessor(bias=10.0)
        # UFAL-like negative log-prob scores: "you" ranks higher (less negative)
        # Without bias: "you" at -0.8 beats "u" at -2.0
        # With bias=10: log(10)≈2.3 added to "u" → -2.0+2.3=0.3 > -0.8 → "u" wins
        result = pp("u", [("you", -0.8), ("u", -2.0)])
        assert result == "u"

    def test_bias_aggressive_negative_scores(self):
        """bias < 1 should penalise identity even with negative UFAL scores."""
        pp = AlnumPostprocessor(bias=0.01)
        # Without bias: "u" at -0.5 beats "you" at -0.8
        # With bias=0.01: log(0.01)≈-4.6 added to "u" → -0.5-4.6=-5.1 → "you" wins
        result = pp("u", [("you", -0.8), ("u", -0.5)])
        assert result == "you"

    def test_bias_neutral(self):
        """bias=1.0 should not change ranking."""
        pp = AlnumPostprocessor(bias=1.0)
        result = pp("u", [("you", -0.8), ("u", -2.0)])
        assert result == "you"  # "you" still wins, no adjustment


class TestNonePostprocessor:
    def test_no_safety_rules(self):
        pp = NonePostprocessor(bias=1.0)
        # Even multi-digit numbers are processed normally
        result = pp("2021", [("twenty twenty one", 0.9), ("2021", 0.1)])
        assert result == "twenty twenty one"


class TestGetPostprocessor:
    def test_alnum(self):
        pp = get_postprocessor("alnum", 1.0)
        assert isinstance(pp, AlnumPostprocessor)

    def test_none(self):
        pp = get_postprocessor("none", 1.0)
        assert isinstance(pp, NonePostprocessor)

    def test_invalid(self):
        with pytest.raises(ValueError):
            get_postprocessor("invalid")


class TestCleanupRules:
    """Tests for rule-based cleanup (Idea 6 from POSTPROCESSING_IDEAS.md)."""

    dummy_beams = [("dummy", -1.0)]

    # --- Rule 6a: Serbian hyphen-prefix removal ---

    def test_serbian_hyphen_prefix_removed(self):
        rules = CleanupRules("sr")
        assert rules.clean("ne", "-ne", self.dummy_beams) == "ne"

    def test_serbian_hyphen_prefix_multiple_words(self):
        rules = CleanupRules("sr")
        assert rules.clean("hvala", "-hvala", self.dummy_beams) == "hvala"
        assert rules.clean("dolazim", "-dolazim", self.dummy_beams) == "dolazim"

    def test_serbian_hyphen_not_removed_when_raw_has_hyphen(self):
        rules = CleanupRules("sr")
        assert rules.clean("-test", "-test", self.dummy_beams) == "-test"

    def test_hyphen_prefix_only_for_serbian(self):
        rules = CleanupRules("de")
        assert rules.clean("ne", "-ne", self.dummy_beams) == "-ne"

    def test_serbian_hyphen_only_output_not_stripped(self):
        """A lone hyphen should not be stripped to empty string."""
        rules = CleanupRules("sr")
        assert rules.clean("x", "-", self.dummy_beams) == "x"

    # --- Rule 6b: Casing-only difference → COPY ---

    def test_casing_only_restored(self):
        rules = CleanupRules("de")
        assert rules.clean("was", "Was", self.dummy_beams) == "was"

    def test_casing_only_dutch(self):
        rules = CleanupRules("nl")
        assert rules.clean("ik", "Ik", self.dummy_beams) == "ik"
        assert rules.clean("wat", "Wat", self.dummy_beams) == "wat"

    def test_casing_only_turkish(self):
        rules = CleanupRules("tr")
        assert rules.clean("bugün", "Bugün", self.dummy_beams) == "bugün"
        assert rules.clean("çok", "Çok", self.dummy_beams) == "çok"

    def test_casing_only_italian(self):
        rules = CleanupRules("it")
        assert rules.clean("questo", "Questo", self.dummy_beams) == "questo"

    def test_casing_real_normalization_preserved(self):
        """If content differs (not just casing), output is preserved."""
        rules = CleanupRules("de")
        assert rules.clean("hab", "habe", self.dummy_beams) == "habe"

    def test_casing_all_caps_to_lower(self):
        rules = CleanupRules("tr")
        assert rules.clean("tmm", "TMM", self.dummy_beams) == "tmm"

    def test_casing_nbr_uppercase(self):
        rules = CleanupRules("tr")
        assert rules.clean("nbr", "NBR", self.dummy_beams) == "nbr"

    # --- Rule 6c: Alphabetic input → non-alphabetic output → COPY ---

    def test_punctuation_only_output_rejected(self):
        rules = CleanupRules("es")
        assert rules.clean("xq", ".", self.dummy_beams) == "xq"
        assert rules.clean("tmb", ".", self.dummy_beams) == "tmb"
        assert rules.clean("hoy", ".", self.dummy_beams) == "hoy"

    def test_punctuation_output_with_alpha_preserved(self):
        """Output with mixed alpha+punct is kept (e.g., 'min.' is valid)."""
        rules = CleanupRules("sr")
        assert rules.clean("min", "min.", self.dummy_beams) == "min."

    def test_question_marks_output_rejected(self):
        rules = CleanupRules("nl")
        assert rules.clean("ben", "????", self.dummy_beams) == "ben"

    def test_exclamation_output_rejected(self):
        rules = CleanupRules("trde")
        assert rules.clean("et", "!", self.dummy_beams) == "et"

    def test_ellipsis_output_rejected(self):
        rules = CleanupRules("trde")
        assert rules.clean("später", "…", self.dummy_beams) == "später"

    def test_non_alpha_raw_not_affected(self):
        """If raw is not alphabetic, rule 6c does not apply."""
        rules = CleanupRules("es")
        assert rules.clean("123", ".", self.dummy_beams) == "."

    # --- Rule 6d: False merge (empty output) for function words → COPY ---

    def test_false_merge_german_du(self):
        rules = CleanupRules("de")
        assert rules.clean("du", "", self.dummy_beams) == "du"

    def test_false_merge_german_auch(self):
        rules = CleanupRules("de")
        assert rules.clean("auch", "", self.dummy_beams) == "auch"

    def test_false_merge_german_da(self):
        rules = CleanupRules("de")
        assert rules.clean("da", "", self.dummy_beams) == "da"

    def test_false_merge_german_echt(self):
        rules = CleanupRules("de")
        assert rules.clean("echt", "", self.dummy_beams) == "echt"

    def test_false_merge_trde_ya(self):
        rules = CleanupRules("trde")
        assert rules.clean("ya", "", self.dummy_beams) == "ya"

    def test_false_merge_unprotected_word_stays_empty(self):
        """Words not in the protected list remain empty (legitimate merge)."""
        rules = CleanupRules("de")
        assert rules.clean("na", "", self.dummy_beams) == ""

    def test_false_merge_no_list_for_language(self):
        """Languages without a protected word list don't trigger rule 6d."""
        rules = CleanupRules("en")
        assert rules.clean("the", "", self.dummy_beams) == ""

    def test_false_merge_case_insensitive(self):
        rules = CleanupRules("de")
        assert rules.clean("Du", "", self.dummy_beams) == "Du"
        assert rules.clean("AUCH", "", self.dummy_beams) == "AUCH"

    # --- Combined rule interaction ---

    def test_serbian_hyphen_then_casing(self):
        """Hyphen removal (6a) followed by casing check (6b)."""
        rules = CleanupRules("sr")
        # "-Ne" → remove hyphen → "Ne", then casing-only vs "ne" → "ne"
        assert rules.clean("ne", "-Ne", self.dummy_beams) == "ne"

    def test_no_rules_for_valid_normalization(self):
        """A genuine normalization passes through all rules unchanged."""
        rules = CleanupRules("de")
        assert rules.clean("hab", "habe", self.dummy_beams) == "habe"

    def test_copy_passes_through(self):
        """COPY (raw == output) is untouched by all rules."""
        rules = CleanupRules("de")
        assert rules.clean("hallo", "hallo", self.dummy_beams) == "hallo"

    def test_split_output_passes_through(self):
        """Multi-word output (SPLIT) is preserved if it contains alpha."""
        rules = CleanupRules("en")
        assert rules.clean("rn", "right now", self.dummy_beams) == "right now"

    # --- Expanded false-MERGE protection (Fix 2) ---

    def test_false_merge_serbian_je(self):
        rules = CleanupRules("sr")
        assert rules.clean("je", "", self.dummy_beams) == "je"

    def test_false_merge_serbian_da(self):
        rules = CleanupRules("sr")
        assert rules.clean("da", "", self.dummy_beams) == "da"

    def test_false_merge_serbian_unprotected(self):
        rules = CleanupRules("sr")
        assert rules.clean("xyz", "", self.dummy_beams) == ""

    def test_false_merge_danish_jeg(self):
        rules = CleanupRules("da")
        assert rules.clean("jeg", "", self.dummy_beams) == "jeg"

    def test_false_merge_danish_ikke(self):
        rules = CleanupRules("da")
        assert rules.clean("ikke", "", self.dummy_beams) == "ikke"

    def test_false_merge_iden_di(self):
        rules = CleanupRules("iden")
        assert rules.clean("di", "", self.dummy_beams) == "di"

    def test_false_merge_iden_the(self):
        rules = CleanupRules("iden")
        assert rules.clean("the", "", self.dummy_beams) == "the"

    def test_false_merge_de_dann(self):
        rules = CleanupRules("de")
        assert rules.clean("dann", "", self.dummy_beams) == "dann"

    def test_false_merge_de_die(self):
        rules = CleanupRules("de")
        assert rules.clean("die", "", self.dummy_beams) == "die"

    def test_false_merge_trde_seni(self):
        rules = CleanupRules("trde")
        assert rules.clean("seni", "", self.dummy_beams) == "seni"

    def test_false_merge_trde_ist(self):
        rules = CleanupRules("trde")
        assert rules.clean("ist", "", self.dummy_beams) == "ist"


class TestConfidenceTriage:
    """Tests for confidence-based triage (Idea 8 from POSTPROCESSING_IDEAS.md)."""

    def setup_method(self):
        self.triage = ConfidenceTriage(high_gap=5.0, low_gap=1.0)

    # --- Classification ---

    def test_classify_high_confidence(self):
        beams = [("you", -1.0), ("u", -7.0)]
        assert self.triage.classify(beams) == ConfidenceTriage.HIGH

    def test_classify_medium_confidence(self):
        beams = [("habe", -2.0), ("hab", -4.5)]
        assert self.triage.classify(beams) == ConfidenceTriage.MEDIUM

    def test_classify_low_confidence(self):
        beams = [("masih", -3.0), ("makasih", -3.5)]
        assert self.triage.classify(beams) == ConfidenceTriage.LOW

    def test_classify_single_beam_is_high(self):
        """Single beam → infinite gap → HIGH."""
        beams = [("word", -2.0)]
        assert self.triage.classify(beams) == ConfidenceTriage.HIGH

    def test_classify_exact_threshold_low(self):
        """Gap exactly at low_gap → LOW."""
        beams = [("a", -2.0), ("b", -3.0)]  # gap = 1.0 == low_gap
        assert self.triage.classify(beams) == ConfidenceTriage.LOW

    def test_classify_exact_threshold_high(self):
        """Gap exactly at high_gap → HIGH."""
        beams = [("a", -2.0), ("b", -7.0)]  # gap = 5.0 == high_gap
        assert self.triage.classify(beams) == ConfidenceTriage.HIGH

    # --- Score gap ---

    def test_score_gap_basic(self):
        beams = [("a", -1.0), ("b", -3.0)]
        assert self.triage.score_gap(beams) == pytest.approx(2.0)

    def test_score_gap_single_beam(self):
        beams = [("a", -1.0)]
        assert self.triage.score_gap(beams) == float("inf")

    # --- should_fallback_to_copy ---

    def test_fallback_low_confidence_with_copy_in_beams(self):
        """Low confidence + raw in beams + large edit → fallback to COPY."""
        # "si" → "pad": edit_ratio = 3/3 = 1.0 ≥ 0.5 → fallback
        beams = [("pad", -3.0), ("si", -3.5), ("xyz", -3.7)]
        assert self.triage.should_fallback_to_copy("si", "pad", beams)

    def test_no_fallback_high_confidence(self):
        """High confidence → never fall back, even if raw is in beams."""
        beams = [("you", -1.0), ("u", -7.0)]
        assert not self.triage.should_fallback_to_copy("u", "you", beams)

    def test_no_fallback_medium_confidence(self):
        """Medium confidence → no fallback."""
        beams = [("habe", -2.0), ("hab", -4.5)]
        assert not self.triage.should_fallback_to_copy("hab", "habe", beams)

    def test_no_fallback_when_already_copy(self):
        """Output == raw → already COPY, no fallback needed."""
        beams = [("hello", -3.0), ("hi", -3.5)]
        assert not self.triage.should_fallback_to_copy("hello", "hello", beams)

    def test_no_fallback_when_empty_output(self):
        """Empty output (MERGE/DELETE) → handled by rule 6d, not triage."""
        beams = [("", -3.0), ("du", -3.5)]
        assert not self.triage.should_fallback_to_copy("du", "", beams)

    def test_no_fallback_when_raw_not_in_beams(self):
        """Low confidence but raw never appears in beams → model unanimously
        favours normalizing, trust it."""
        beams = [("correct", -3.0), ("also_correct", -3.5)]
        assert not self.triage.should_fallback_to_copy("raw", "correct", beams)

    def test_fallback_raw_in_lower_beam(self):
        """Raw appears as beam #3 — still triggers fallback at low confidence."""
        beams = [("wrong", -3.0), ("other", -3.3), ("raw", -3.8)]
        assert self.triage.should_fallback_to_copy("raw", "wrong", beams)

    # --- Custom thresholds ---

    def test_custom_thresholds(self):
        """Verify custom gap thresholds work."""
        strict = ConfidenceTriage(high_gap=10.0, low_gap=3.0)
        beams = [("norm", -2.0), ("raw", -4.0)]  # gap = 2.0
        # gap=2.0 < low_gap=3.0 → LOW
        assert strict.classify(beams) == ConfidenceTriage.LOW
        assert strict.should_fallback_to_copy("raw", "norm", beams)

    # --- Integration with CleanupRules ---

    def test_triage_runs_after_cleanup_rules(self):
        """Cleanup rules run first, then triage gates the result."""
        rules = CleanupRules("it")
        # Low confidence: gap = 0.5 < 1.0, raw "Italia" in beams
        # edit_ratio("Italia", "Unione Europea") = 0.86 ≥ 0.5 → large edit → fallback
        beams = [("Unione Europea", -3.0), ("Italia", -3.5)]
        # Cleanup rules won't touch "Unione Europea"
        # Triage sees low confidence + raw in beams + large edit → COPY
        assert rules.clean("Italia", "Unione Europea", beams) == "Italia"

    def test_triage_preserves_high_confidence_normalization(self):
        """High-confidence normalization survives triage."""
        rules = CleanupRules("de")
        # High confidence: gap = 6.0 > 5.0
        beams = [("habe", -1.0), ("hab", -7.0)]
        assert rules.clean("hab", "habe", beams) == "habe"

    def test_triage_preserves_medium_confidence_normalization(self):
        """Medium-confidence normalization survives triage."""
        rules = CleanupRules("de")
        # Medium confidence: gap = 3.0, between 1.0 and 5.0
        beams = [("habe", -2.0), ("hab", -5.0)]
        assert rules.clean("hab", "habe", beams) == "habe"

    def test_cleanup_rules_still_apply_before_triage(self):
        """Cleanup rules fix artifacts before triage evaluates."""
        rules = CleanupRules("sr")
        # Rule 6a strips hyphen: "-ne" → "ne" → matches raw → COPY
        # Triage doesn't even see a normalization to gate
        beams = [("-ne", -1.0), ("ne", -7.0)]
        assert rules.clean("ne", "-ne", beams) == "ne"

    def test_triage_does_not_affect_merge_protection(self):
        """Rule 6d restores protected words; triage doesn't override."""
        rules = CleanupRules("de")
        # Output "" → rule 6d restores to "du" (== raw) → triage sees COPY
        beams = [("", -3.0), ("du", -3.5)]
        assert rules.clean("du", "", beams) == "du"

    def test_triage_does_not_affect_casing_correction(self):
        """Rule 6b corrects casing to raw; triage sees COPY, no further action."""
        rules = CleanupRules("de")
        # "Was" → rule 6b → "was" (== raw) → triage sees COPY
        beams = [("Was", -3.0), ("was", -3.5)]
        assert rules.clean("was", "Was", beams) == "was"

    def test_low_confidence_normalization_without_copy_in_beams(self):
        """Low confidence but model never considered COPY → keep normalization."""
        rules = CleanupRules("en")
        # gap = 0.5 < 1.0 → LOW, but "smth" not in beams
        beams = [("something", -3.0), ("some thing", -3.5)]
        assert rules.clean("smth", "something", beams) == "something"


class TestEditDistance:
    """Tests for edit_ratio (Idea 2 from POSTPROCESSING_IDEAS.md)."""

    # --- edit_ratio ---

    def test_identical_strings(self):
        assert edit_ratio("hello", "hello") == 0.0

    def test_completely_different(self):
        assert edit_ratio("abc", "xyz") == 1.0

    def test_empty_strings(self):
        assert edit_ratio("", "") == 0.0

    def test_one_empty(self):
        assert edit_ratio("abc", "") == 1.0
        assert edit_ratio("", "abc") == 1.0

    def test_single_char_edit(self):
        # "oduziti" → "odužiti": 1 substitution, len=7
        assert edit_ratio("oduziti", "odužiti") == pytest.approx(1 / 7)

    def test_elongation_reduction(self):
        # "zagrebbb" → "zagreb": 2 deletions, max_len=8
        assert edit_ratio("zagrebbb", "zagreb") == pytest.approx(2 / 8)

    def test_elongation_with_substitution(self):
        # "joeer" → "joder": 1 substitution at pos 2 (e→d), both len=5
        ratio = edit_ratio("joeer", "joder")
        assert ratio == pytest.approx(1 / 5)

    def test_hallucination_large_edit(self):
        # "Italia" → "Unione Europea": very different
        ratio = edit_ratio("Italia", "Unione Europea")
        assert ratio > 0.5

    def test_hallucination_short_word(self):
        # "si" → "pad": completely different
        ratio = edit_ratio("si", "pad")
        assert ratio > 0.5

    def test_diacritic_only(self):
        # "mecevi" → "mečevi": 1 substitution, len=6
        assert edit_ratio("mecevi", "mečevi") == pytest.approx(1 / 6)

    # --- Integration: edit distance prevents triage fallback for small edits ---

    def test_small_edit_not_reverted_by_triage(self):
        """Elongation reduction trusted at low confidence (Idea 2)."""
        triage = ConfidenceTriage()
        # "joeer" → "joder": ratio=0.4 < 0.5 → trust normalization
        beams = [("joder", -3.0), ("joeer", -3.5)]
        assert not triage.should_fallback_to_copy("joeer", "joder", beams)

    def test_diacritic_addition_not_reverted_by_triage(self):
        """Diacritic addition trusted at low confidence (Idea 2)."""
        triage = ConfidenceTriage()
        # "oduziti" → "odužiti": ratio=0.14 < 0.5 → trust
        beams = [("odužiti", -3.0), ("oduziti", -3.5)]
        assert not triage.should_fallback_to_copy("oduziti", "odužiti", beams)

    def test_elongation_not_reverted_by_triage(self):
        """Repeated-char removal trusted at low confidence (Idea 2)."""
        triage = ConfidenceTriage()
        # "zagrebbb" → "zagreb": ratio=0.25 < 0.5 → trust
        beams = [("zagreb", -3.0), ("zagrebbb", -3.5)]
        assert not triage.should_fallback_to_copy("zagrebbb", "zagreb", beams)

    def test_hallucination_still_reverted_by_triage(self):
        """Large edit (hallucination) still reverted at low confidence."""
        triage = ConfidenceTriage()
        # "Italia" → "Unione Europea": ratio=0.86 ≥ 0.5 → fallback
        beams = [("Unione Europea", -3.0), ("Italia", -3.5)]
        assert triage.should_fallback_to_copy("Italia", "Unione Europea", beams)

    def test_short_word_hallucination_still_reverted(self):
        """Short-word hallucination still reverted at low confidence."""
        triage = ConfidenceTriage()
        # "si" → "pad": ratio=1.0 ≥ 0.5 → fallback
        beams = [("pad", -3.0), ("si", -3.5)]
        assert triage.should_fallback_to_copy("si", "pad", beams)

    def test_custom_edit_ratio_threshold(self):
        """Custom max_edit_ratio respected."""
        # Strict threshold: only very small edits trusted
        strict = ConfidenceTriage(max_edit_ratio=0.2)
        # "joeer" → "joder": ratio=0.4 ≥ 0.2 → fallback
        beams = [("joder", -3.0), ("joeer", -3.5)]
        assert strict.should_fallback_to_copy("joeer", "joder", beams)

    def test_cleanup_rules_with_edit_distance(self):
        """Full CleanupRules pipeline: small edits survive triage."""
        rules = CleanupRules("sr")
        # "nece" → "neće": ratio=1/4=0.25 < 0.5 → trust normalization
        beams = [("neće", -3.0), ("nece", -3.5)]
        assert rules.clean("nece", "neće", beams) == "neće"


class TestSafetyClean:
    """Tests that safety_clean() applies the 4 safety rules without
    dict validation or confidence triage."""

    def test_casing_only_reverts_to_copy(self):
        rules = CleanupRules("en")
        assert rules.safety_clean("Hello", "hello") == "Hello"

    def test_punctuation_only_reverts_to_copy(self):
        rules = CleanupRules("en")
        assert rules.safety_clean("abc", "...") == "abc"

    def test_false_merge_protected_word(self):
        rules = CleanupRules("de")
        assert rules.safety_clean("ich", "") == "ich"

    def test_hyphen_prefix_serbian(self):
        rules = CleanupRules("sr")
        assert rules.safety_clean("nece", "-neće") == "neće"

    def test_no_dict_or_triage(self):
        """safety_clean does not apply confidence triage — it has no
        beam_pairs argument and cannot fallback based on confidence."""
        rules = CleanupRules("en")
        # A large edit that would trigger confidence triage in clean()
        # passes through safety_clean unchanged.
        assert rules.safety_clean("abc", "xyz") == "xyz"

    def test_safety_clean_matches_clean_safety_portion(self):
        """safety_clean output matches the safety-rule portion of clean()
        when dict validation and triage are not triggered."""
        rules = CleanupRules("sr")
        raw, output = "nece", "-neće"
        beams = [("-neće", -1.0)]
        safety_result = rules.safety_clean(raw, output)
        # clean() applies safety rules first, then triage (which won't
        # trigger here because there's no COPY candidate in beams)
        clean_result = rules.clean(raw, output, beams)
        assert safety_result == clean_result


# ---------------------------------------------------------------------------
# select_index: the beam the postprocessor chose, by index
# ---------------------------------------------------------------------------

import itertools  # noqa: E402

import pytest  # noqa: E402

from mlnorm.postprocessor import AlnumPostprocessor, NonePostprocessor  # noqa: E402


@pytest.mark.parametrize("cls", [AlnumPostprocessor, NonePostprocessor])
@pytest.mark.parametrize("bias", [0.5, 1.0, 2.0, 50.0])
def test_select_index_names_the_candidate_call_returns(cls, bias):
    """Exhaustive over small beam lists: ties, duplicate strings, identity
    candidates in any position."""
    pp = cls(bias)
    raw = "abc"
    texts = ["abc", "abd", "abd", "x"]
    scores = [-0.5, -0.5, -0.2, -1.0]
    for perm in itertools.permutations(range(4)):
        beams = [(texts[i], scores[i]) for i in perm]
        index = pp.select_index(raw, beams)
        assert beams[index][0] == pp(raw, beams)


def test_select_index_keeps_beam_order_on_ties():
    pp = AlnumPostprocessor(1.0)
    beams = [("first", -0.3), ("second", -0.3)]
    assert pp.select_index("raw", beams) == 0 and pp("raw", beams) == "first"


def test_select_index_prefers_the_first_beam_of_a_duplicated_string():
    """Two beams decode to the same string: the higher-ranked one is chosen."""
    pp = AlnumPostprocessor(1.0)
    assert pp.select_index("raw", [("same", -0.1), ("same", -0.1), ("other", -0.5)]) == 0


def test_select_index_is_none_for_a_passthrough_or_no_beams():
    assert AlnumPostprocessor(1.0).select_index("...", [("x", -0.1)]) is None
    assert AlnumPostprocessor(1.0).select_index("12", [("x", -0.1)]) is None
    assert NonePostprocessor(1.0).select_index("abc", []) is None
