"""Bulk declarations and encoding against outputs of the real 5.9.0 collator.

The fixture was produced by ufal/data/training_data.py, with its original
ByT5Tokenizer in the ufal environment. It is independent of mlnorm's encoder.
Tokenizer tests need torch/transformers and the pinned local cache, not weights
or network. See docs/UFAL_ID_VI_COMPATIBILITY_VERIFICATION_vi.md.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

yaml = pytest.importorskip("yaml", reason="needs PyYAML: pip install 'mlnorm[yaml]'")

from mlnorm.bulk_tokens import build_normalizer, build_plan
from mlnorm.resource_registry import resolve_revision

PROJECT = Path(__file__).resolve().parents[1]
# The declarations under test (checkpoint, revision, compatibility); see the
# fixture's header for when it can be removed.
CONFIG = yaml.safe_load((PROJECT / "tests/data/ufal_bulk_compat_fixture.yaml").read_text())
REFERENCE = json.loads((PROJECT / "tests/data/ufal_id_vi_training_encoding.json").read_text())


@pytest.mark.parametrize("lang", ["id", "vi"])
def test_bulk_uses_language_declaration_instead_of_legacy_default(lang):
    declaration = CONFIG["models"][lang]
    assert lang not in CONFIG["blocked_models"]
    assert declaration["revision"] == resolve_revision(declaration["model"])
    normalizer = build_normalizer(CONFIG, lang, "cpu")
    backend = normalizer._ensure_backend()
    assert backend._compatibility_map[declaration["model"]] == {
        "whitespace": "spaced", "target_format": "plain", "sentinel_id_0_model": 259,
    }
    assert CONFIG["default_compatibility"] == {
        "whitespace": "legacy", "target_format": "plain", "sentinel_id_0_model": 383,
    }


def test_plan_unblocks_id_vi_and_still_isolates_oversized_target(tmp_path):
    for dataset, lang, records in [
        ("SmSA", "id", [["makasih"]]), ("VNTC", "vi", [["chào"]]),
        ("DBRD", "nl", [["goed"], ["x" * 844]]),
    ]:
        folder = tmp_path / "raw" / dataset / "task"
        folder.mkdir(parents=True)
        (folder / "meta.json").write_text(json.dumps({"lang": lang}))
        (folder / "train.tokens.jsonl").write_text("".join(
            json.dumps({"sentence_idx": i, "tokens": words}) + "\n"
            for i, words in enumerate(records)))
    plan = build_plan(tmp_path / "raw", tmp_path / "run", CONFIG)
    assert plan["expected"]["slots"] == 4
    assert plan["runnable"]["files"] == 3
    assert plan["runnable"]["slots"] == 3
    assert plan["expected"]["shards"] - plan["runnable"]["shards"] == 1


@pytest.mark.parametrize("lang", ["id", "vi"])
def test_actual_tokenizer_and_remap_match_training_fixture(lang, monkeypatch):
    torch = pytest.importorskip("torch", reason="needs torch: pip install 'mlnorm[ufal]'")
    pytest.importorskip("transformers", reason="needs transformers: pip install 'mlnorm[ufal]'")
    from mlnorm.backends.ufal.inference import ModelBundle, ModelRegistry
    from mlnorm.backends.ufal.input_construction import build_sentinel_input
    from mlnorm.models import Token, TokenKind

    monkeypatch.setenv("MLNORM_NETWORK_POLICY", "offline")
    declaration = CONFIG["models"][lang]
    path = declaration["model"]
    registry = ModelRegistry(device="cpu", compatibility_map={path: declaration["compatibility"]})
    try:
        tokenizer, origin = registry._get_or_load_tokenizer(path)
    except RuntimeError as exc:
        pytest.skip(f"pinned tokenizer unavailable locally: {exc}")
    # Only the config is needed to exercise the exact runtime remap method.
    model = SimpleNamespace(config=SimpleNamespace(vocab_size=384))
    compat = registry._build_compatibility(model, path, declaration["revision"],
                                            tokenizer, tokenizer_source=origin)
    registry._bundles[id(model)] = ModelBundle(model, tokenizer, compat)
    assert not compat.needs_sentinel_remap
    assert compat.sentinel_id_0_tokenizer == compat.sentinel_id_0_model == 259
    assert compat.target_format == "plain"
    source = REFERENCE["languages"][lang]
    assert [tokenizer.convert_tokens_to_ids(f"<extra_id_{i}>") for i in range(2)] == [259, 260]
    for case in source["cases"]:
        tokens = [Token(w, 0, len(w), TokenKind.WORD, True) for w in case["words"]]
        text = build_sentinel_input(tokens, case["slot"], whitespace=compat.whitespace)
        assert text == case["text"]
        encoded = tokenizer([text], padding=True, truncation=False,
                            pad_to_multiple_of=8, return_tensors="pt")
        actual_ids = registry.remap_input_ids(encoded.input_ids, model)
        assert actual_ids.tolist() == case["train_batch"]["input_ids"]
        assert encoded.attention_mask.tolist() == case["train_batch"]["attention_mask"]
        target = tokenizer([case["label"]], padding=True, truncation=True,
                           pad_to_multiple_of=8, max_length=source["decoder_max_length"],
                           return_tensors="pt")
        labels = target.input_ids.clone()
        labels[labels == tokenizer.pad_token_id] = -100
        assert labels.tolist() == case["train_batch"]["labels"]
        assert target.attention_mask.tolist() == case["train_batch"]["decoder_attention_mask"]
        # Applying the original-family convention must fail this reference.
        legacy = build_sentinel_input(tokens, case["slot"], whitespace="legacy")
        assert tokenizer(legacy).input_ids != case["untruncated_ids"]
        wrong_ids = actual_ids.clone()
        mask = wrong_ids >= 259
        wrong_ids[mask] = 642 - wrong_ids[mask]
        assert not torch.equal(wrong_ids, actual_ids)
