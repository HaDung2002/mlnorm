# Overview

## What MLNorm does

Lexical normalization rewrites non-standard words in user-generated text into
their standard form while keeping the rest of the text as it is: `u` → `you`,
`wanna` → `want to`, `gr8` → `great`. MLNorm wraps this task in a toolkit that
you install with pip and use from Python or the command line, for 15 languages
and two code-switched varieties.

Every normalization names **its language and its backend**. There is no default
backend and, unless you opt into the experimental detection, no language
guessing.

```python
from mlnorm import Normalizer

nz = Normalizer(lang="en", backend="mfr",
                backend_config={"normdict_dir": "dicts"})
print(nz.normalize("u r late").text)   # you are late
```

## The three backends

| Backend | How it normalizes | What you provide | Runs offline |
|---|---|---|---|
| [MFR](guides/mfr.md) | Most-frequent replacement: looks each token up in a normalization dictionary | A dictionary you build with `mlnorm dict-build` from your own annotated data (none is shipped) | Yes |
| [UFAL](guides/ufal.md) | ByT5 sequence-to-sequence checkpoints: the ÚFAL MultiLexNorm 2021 models, plus MLNorm's own checkpoints for five more languages | The `ufal` extra (PyTorch, Transformers); checkpoints are downloaded from the Hugging Face Hub and cached | After the checkpoints are cached |
| [LLM](guides/llm.md) | A large language model answers one normalization per token slot (**token mode**) | The `llm` extra, a model, an OpenAI-compatible endpoint, an API key if needed, and the model's token limits | Only with a local server |

All three are **Supported** in 0.1.1, for all 17 language profiles, with the
limits described in each guide. The LLM backend is supported in token mode with
the `openai` and `local` providers only.

How to choose:

- **MFR** is fast, deterministic and needs no model, but it only knows the
  mappings in your dictionary: a token it has not seen is copied unchanged.
- **UFAL** generalizes beyond a dictionary and runs on CPU or GPU, but needs
  PyTorch and a checkpoint per language.
- **LLM** uses whichever model you configure. Quality and cost depend entirely
  on that model, and every request sends your text to the configured endpoint.

Output quality differs between languages, backends and models. MLNorm 0.1 has
had no systematic manual review per language; review a sample of your own data
before relying on the output ([Known limitations](scope.md#known-limitations)).

## Two input paths

MLNorm accepts two kinds of input, and they behave differently.

| | Raw text | Token slots (pre-tokenized) |
|---|---|---|
| You pass | Strings | Lists of tokens |
| Python | {py:meth}`Normalizer.normalize <mlnorm.Normalizer.normalize>`, {py:meth}`~mlnorm.Normalizer.normalize_batch` | {py:meth}`~mlnorm.Normalizer.normalize_tokens`, {py:func}`~mlnorm.normalize_tokens_file`, {py:func}`~mlnorm.normalize_tokens_dir` |
| CLI | `mlnorm normalize`, `mlnorm normalize-dataset` | `mlnorm normalize-tokens`, `mlnorm normalize-dataset --token-level` (CoNLL-U) |
| Tokenization | The language profile's tokenizer splits the text; the output text is rebuilt from the normalized tokens | Your tokens are used as they are |
| You get | Normalized text, optionally with per-token details and character alignment | Exactly one output per input token, in the same order |

Choose token slots when your data is already tokenized, for example to score
against gold annotations. Raw text in Japanese, Korean and Thai is
**Experimental**; token slots in those languages are supported. See
[](guides/input-output.md) for the full contract.

## What else is in the toolkit

- **Dictionary building and checking**: `mlnorm dict-build` and `mlnorm dict-verify` ([MFR guide](guides/mfr.md)).
- **Dataset directories**: text, CSV and CoNLL-U files normalized in place of a whole tree ([](guides/datasets.md)).
- **Evaluation**: `mlnorm evaluate` and `mlnorm compare` score predictions against gold `.norm` files ([](guides/evaluation.md)).
- **Resource management**: `mlnorm download` and `mlnorm resources` fetch and check UFAL checkpoints ([](guides/resources.md)).

## What MLNorm does not provide

- No ready-made dictionaries and no managed data resources: MLNorm 0.1 downloads
  none. You build dictionaries from data you are allowed to use.
- No bundled model weights or datasets: UFAL checkpoints come from the Hugging
  Face Hub, LLMs from the provider you configure.
- No preservation of the input's exact formatting in raw-text mode: whitespace
  and Unicode are normalized before tokenization ([details](guides/input-output.md#raw-text)).
