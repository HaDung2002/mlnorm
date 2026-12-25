# What 0.1 supports

MLNorm 0.1.2 sorts its features into three groups. Code for some unsupported
features is still present in the package; that does not make it part of the
supported scope.

**Supported**
: Works as documented and is covered by the release checks. Support means that
  a feature behaves as described, not that its output is equally good for every
  language.

**Experimental**
: Available, but not yet settled or validated. Behaviour and output may change
  in a later release.

**Not supported in 0.1**
: Outside the supported scope of this release, even where the code or an option
  exists. Do not rely on it.

## By backend

| Backend | Status | Languages | What you provide |
|---|---|---|---|
| MFR | Supported | All 17 profiles | A normalization dictionary you build with `mlnorm dict-build` (none is shipped) |
| UFAL | Supported | All 17 profiles: twelve by default; `id`, `vi`, `ja`, `ko`, `th` with explicit configuration | The `ufal` extra; checkpoints are downloaded from the Hugging Face Hub |
| LLM | Supported in **token mode** with the `openai` and `local` providers | All 17 profiles | The `llm` extra, a model, an endpoint, an API key if needed, and the model's token limits |
| Cascade | Experimental | — | — |

## By input

| Input | `ja`, `ko`, `th` | The other 14 profiles |
|---|---|---|
| Token slots (pre-tokenized) | Supported | Supported |
| Raw text | Experimental: the segmentation has not been verified | Supported |

The 17 profiles are 15 languages and two code-switched varieties (`iden`,
`trde`); see [](reference/languages.md).

## Experimental

- Raw-text input in Japanese, Korean and Thai, with any backend, because the
  segmentation has not been verified. Token slots in these languages are supported.
- `scoring: slot_logprobs` of the LLM backend, except with the one configuration
  it was checked with ([](guides/llm.md#a-score-for-each-slot)).
- The **cascade** backend (`backend="cascade"`), which chains backends by
  confidence thresholds that are not calibrated across backends.
- Language detection with `lang="auto"` / `--lang auto` (`auto` extra), which is
  unreliable on short, noisy or code-switched text.
- `--enhance`, `--merge-repair` and `--casing restore` (Python: `enhance=`,
  `merge_repair=`, `casing="restore"`).
- Third-party backend plugins (entry-point group `mlnorm.backends`).
- The `vlsp-txt` format of `normalize-dataset`.

These pages mention experimental features only to label them; they are not
documented as part of the supported workflow.

## Not supported in 0.1

These remain in the code but are outside the supported scope:

- **LLM string mode and document context**: `mode: string`, `--document`,
  `Normalizer.normalize_document` and `Normalizer.document_session`. When a
  request fails or a guard rejects its output, string mode falls back to another
  backend or to the unchanged input, and only a log message records it.
- **The `anthropic` and `huggingface` LLM providers** and the `llm-huggingface`
  extra. They have not been verified against the real SDKs.
- **Dictionary validation in the UFAL backend**: `--dict-validation`,
  `--dict-path`, `--freq-path`, `--lambda-freq`, `--oov-penalty`.
- **Downloading managed data resources** (`mlnorm download --resource` /
  `--all`): no data resource is provided ([](guides/resources.md)).
- **A public API for bulk UFAL processing.** For large files, use
  `mlnorm normalize-tokens` with `--checkpoint`.
- **Russian, and Windows.**

## Known limitations

No manual review per language
: MLNorm 0.1 has had no systematic manual review of its output by speakers of
  each language, and quality is not equal across languages, backends and
  models. Output from one LLM configuration was screened with automatic checks
  and compared with annotated data; that screening found content errors, such
  as words rewritten in another script, and cannot find every error. Review a
  sample for your language and data before relying on the output.

Raw text in Japanese, Korean and Thai
: Raw text goes through a segmenter: fugashi/UniDic (falling back to SudachiPy)
  for `ja`, whitespace (eojeol) for `ko`, PyThaiNLP `newmm` for `th`. Its
  agreement with the tokenization of the training data has not been verified.
  Prefer token slots when your data is already tokenized that way.

What a resume does not check yet
: A `normalize-tokens` checkpoint records the `--backend-config` file as
  written. An MFR dictionary is recorded by its path, not its content, and a
  cascade's stages without their defaults or their dictionaries' content. An LLM
  run started from the Python API does not record the `Normalizer` options
  (`bias`, `casing`, `abstain_below`, ...). Keep these unchanged between a
  failed attempt and its resume, or start a new run. The run manifest records
  the SHA-256 of each MFR dictionary as it was loaded.

Scores are not comparable across backends
: `abstain_below` and `abstain_margin` compare against each backend's own
  score, on its own scale ([](guides/input-output.md#scores-and-abstention)).
  Scores of the LLM backend are not comparable across models, servers or
  `scoring` settings either ([](guides/llm.md#scores)).

## Planned, not in 0.1.2

Improvements to raw-string handling and to the cascade are planned for a later
release. They are not part of 0.1.2 and are not described in these pages.
