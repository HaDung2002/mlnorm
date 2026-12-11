# MLNorm — Multilingual Lexical Normalization Toolkit

MLNorm turns raw user-generated text into normalized text — for example `u r late` → `you are late`. It supplies the tokenization front-end and the reconstruction back-end around a **pluggable normalization backend**: UFAL ByT5 models, a dictionary-lookup baseline (MFR), LLMs, or a cascade of these, behind one Python API and one CLI. Because tokenization and evaluation stay the same, backends can be compared on equal terms. Pre-tokenized data (one normalization per input token) is supported as well. Language profiles exist for 17 language varieties; their verification status is listed under [Language profiles](#language-profiles).

MLNorm 0.1 is in development. Install it from a checkout of this repository.

## Language profiles

A profile sets the tokenizer and casing for a language and names the UFAL checkpoint used by default. A profile existing does not mean the language is verified end to end:

- **Declared** (the twelve original MultiLexNorm 2021 checkpoints, released by ÚFAL): mlnorm ships the input/output convention for the pinned revision, so the default API and CLI use it. The code-switched `iden` and `trde` were each checked on their own before being declared.
- **Convention pending** (`ja`, `ko`, `th`): no convention is declared yet, so the UFAL backend refuses these checkpoints rather than guessing one.
- **Explicit selection only** (`id`, `vi`): fine-tuned checkpoints with a declared convention whose support in 0.1 depends on verification and on their release terms. They are not used through the profile and not offered by `mlnorm download`; select one explicitly to try it, e.g. `model_map={"vi": "hadung1802/ufal-vi"}`.

| Code | Language | Tokenizer | Lowercase | UFAL checkpoint | Status |
|------|----------|-----------|-----------|-----------------|--------|
| en | English | whitespace_social | Yes | `ufal/byt5-small-multilexnorm2021-en` | Declared |
| es | Spanish | whitespace_social | Yes | `ufal/byt5-small-multilexnorm2021-es` | Declared |
| hr | Croatian | whitespace_social | Yes | `ufal/byt5-small-multilexnorm2021-hr` | Declared |
| da | Danish | whitespace_social | No | `ufal/byt5-small-multilexnorm2021-da` | Declared |
| de | German | whitespace_social | No | `ufal/byt5-small-multilexnorm2021-de` | Declared |
| it | Italian | whitespace_social | No | `ufal/byt5-small-multilexnorm2021-it` | Declared |
| nl | Dutch | whitespace_social | No | `ufal/byt5-small-multilexnorm2021-nl` | Declared |
| sl | Slovenian | whitespace_social | Yes | `ufal/byt5-small-multilexnorm2021-sl` | Declared |
| sr | Serbian | whitespace_social | Yes | `ufal/byt5-small-multilexnorm2021-sr` | Declared |
| tr | Turkish | whitespace_social | No | `ufal/byt5-small-multilexnorm2021-tr` | Declared |
| iden | Indonesian-English | whitespace_social | Yes | `ufal/byt5-small-multilexnorm2021-iden` | Declared |
| trde | Turkish-German | whitespace_social | Yes | `ufal/byt5-small-multilexnorm2021-trde` | Declared |
| id | Indonesian | whitespace_social | No | [`hadung1802/ufal-id`](https://huggingface.co/hadung1802/ufal-id) | Explicit selection only |
| vi | Vietnamese | whitespace_social | No | [`hadung1802/ufal-vi`](https://huggingface.co/hadung1802/ufal-vi) | Explicit selection only |
| ja | Japanese | ja_sudachi | No | [`hadung1802/ufal-ja`](https://huggingface.co/hadung1802/ufal-ja) | Convention pending |
| ko | Korean | ko_eojeol | No | [`hadung1802/ufal-ko`](https://huggingface.co/hadung1802/ufal-ko) | Convention pending |
| th | Thai | thai_newmm | No | [`hadung1802/ufal-th`](https://huggingface.co/hadung1802/ufal-th) | Convention pending |

The MFR and LLM backends use the same profiles for tokenization but not these checkpoints. Raw Japanese and Thai text needs a segmenter (`japanese` or `japanese-sudachi`, `thai` extras); pre-tokenized input does not.

## Installation

From a checkout of this repository (Python 3.10–3.12):

```bash
python -m pip install .              # core: MFR and Cascade backends
python -m pip install '.[ufal]'      # add extras as needed, e.g. the UFAL backend
```

The core package depends only on `huggingface_hub` and runs the MFR and Cascade backends. Every `Normalizer` and normalization command names its language and backend explicitly (`lang=`/`backend=`, `--lang`/`--backend`); there is no default backend. The UFAL backend needs the `ufal` extra. Optional extras:

| Extra | Adds |
|-------|------|
| `ufal` | UFAL ByT5 backend (PyTorch, Transformers) |
| `llm` | LLM backend for OpenAI-compatible APIs, with PyYAML for `--backend-config` |
| `llm-huggingface` | LLM backend running Hugging Face models in-process, with PyYAML for `--backend-config` |
| `auto` | Language detection for `lang="auto"` (langdetect) |
| `yaml` | YAML configuration files (`--backend-config`, `dict-build --config`) without an LLM extra |
| `eval` | sacrebleu chrF in evaluation |
| `thai`, `japanese`, `japanese-sudachi` | Segmenters for raw Thai and Japanese text |
| `all` | `ufal`, `llm`, `auto`, `thai`, `japanese`, plus accelerate |
| `dev` | pytest, pytest-cov, jsonschema, sacrebleu |

`Normalizer.check_requirements()`, run automatically by `mlnorm normalize`, names any missing extra before work starts.

**Upgrading code that relied on the old UFAL default.** Earlier versions used the UFAL backend when none was named. Name it now: `Normalizer("en")` becomes `Normalizer("en", backend="ufal")`, and CLI commands such as `mlnorm normalize --lang en --input posts.txt` gain `--backend ufal`.

**Upgrading LLM configurations.** The LLM backend now needs `provider` and `model` in its configuration and runs in token mode unless `mode: string` is set, so its limits (`context_window_tokens`, `max_output_tokens`) are required too, except with the `huggingface` provider. A `normalize-tokens` checkpoint written with a configuration that left out `mode` recorded `mode: string` and does not resume under the new default; add `mode: string` to that configuration to resume it (`normalize-tokens` uses the token protocol either way), or start a new run with a new checkpoint path.

**Upgrading LLM endpoints and credentials.** An LLM `endpoint` with credentials in it is now refused before any request; move the key to `api_key_file` or the provider's environment variable. The endpoint no longer defaults to `http://localhost:8000/v1`: `provider: local` must name its server (write `endpoint: http://localhost:8000/v1` to keep the old address), and `provider: openai` without an endpoint now sends to `https://api.openai.com/v1` — before, it went to localhost — and ignores `OPENAI_BASE_URL`; to use another server, set `endpoint`. An endpoint must be an `http(s)://` URL with a host. Under `MLNORM_NETWORK_POLICY=offline` or `explicit`, only a `localhost` or loopback-IP host is called: `0.0.0.0` is not one, so reach a server listening on all interfaces at `http://127.0.0.1:<port>`. Requests to a loopback endpoint no longer go through a proxy set in the environment, nor follow redirects. A `normalize-tokens` checkpoint records the endpoint requests went to, and resumes only with the same one: an `openai` checkpoint written without an endpoint by an earlier version recorded localhost and cannot be resumed, while a `local` one resumes once that same URL is written in the configuration. A checkpoint that recorded a credential (an inline `api_key` in a cascade's LLM stage, or credentials in an endpoint) cannot be resumed either: start a new run with a new checkpoint and output path, and delete that checkpoint or restrict access to it, since it holds the key. `anthropic` and `huggingface` ignore the endpoint and their checkpoints resume as before; changing only the key stays compatible.

**Upgrading UFAL configurations.** UFAL no longer falls back to a guessed convention: a checkpoint without a declared one is refused before its weights are loaded (see [Backends and resources](#backends-and-resources)). A `compatibility_map` entry must now state `whitespace`, `target_format` and `sentinel_id_0_model` together, and a checkpoint loaded from a local directory needs one. A `normalize-tokens` checkpoint written by an earlier version does not record which checkpoint, revision and convention produced its slots, so it cannot be resumed; start a new run with a new checkpoint and output path.

**Upgrading checkpoints written from the Python API.** A `normalize_tokens_file` checkpoint for the MFR, UFAL or cascade backend now records the run's configuration: the Normalizer options that change its tokens, the backend's arguments as they take effect, each MFR dictionary by the SHA-256 of its content, and a cascade's stages in order with their thresholds and settings. A dictionary rewritten at the same path no longer resumes, and one that changes after a run recorded it is not loaded. A checkpoint an earlier version wrote from the API recorded none of this (`config: null`) and cannot be resumed; start a new run with a new checkpoint and output path. LLM checkpoints, and checkpoints written by `mlnorm normalize-tokens`, are unchanged.

**What a resume does not check yet.** A `mlnorm normalize-tokens` checkpoint records the `--backend-config` file as written: an MFR dictionary by its path, not its content, and a cascade's stages without their defaults or their dictionaries' content. An LLM run started from the Python API does not record the Normalizer options (`bias`, `casing`, `abstain_below`, ...). Keep these unchanged between a failed attempt and its resume, or start a new run. The run manifest records the SHA-256 of each MFR dictionary as it was loaded.

**Upgrading `dict-build` commands.** `dict-build` now builds under `--observation-policy context_free_v1` by default when the sources are given as flags; pass `--observation-policy independent` to keep the old rules, for example to extend a `--base` built that way. A `--config` file sets each source's settings itself: its `multilexnorm` source still defaults to `observation_policy: independent`, so set `observation_policy: context_free_v1` there to get the new default. A `--base` path that does not exist is an error. Without `--sources` it uses only the sources whose input you give (`--data-dir`/`--train`, `--wortschatz-dir`, `--hunspell-dir`, `--user-lexicon`, `--llm-dict-dir`/`--llm-dict`), and an input path that does not exist is an error.

**Managed data resources are not downloaded in 0.1.** Earlier development versions downloaded the managed data resources (`normdict`, `wortschatz`, `hunspell`, `dict`, `multilexnorm++`) from the `hadung1802/mlnorm-resources` dataset on demand. This release provides none of them: nothing fetches them on demand, and `mlnorm download --resource NAME` or `--all` reports this and exits with status 1 without downloading. Pass your own files instead (`normdict_paths`/`normdict_dir` for MFR; `--data-dir`/`--train`, `--wortschatz-dir`, `--hunspell-dir`, `--llm-dict-dir` for `dict-build`). A copy you already have in `MLNORM_RESOURCES_DIR` or the Hugging Face cache is still used. UFAL checkpoints are downloaded as before.

## Quick start (offline)

This example uses the MFR backend, which normalizes by dictionary lookup. It needs no network access, model or extra: build a small dictionary from MultiLexNorm-format data — one `raw<TAB>normalized` pair per line, a blank line between sentences — and normalize with it.

```bash
printf 'u\tyou\nr\tare\nlate\tlate\n\nwanna\twant to\ngo\tgo\n\n' > train.norm
mlnorm dict-build --lang en --sources multilexnorm --train train.norm \
    --observation-policy context_free_v1 --output dicts/en.normdict.json
mlnorm dict-verify dicts --strict
```

### Python

```python
from mlnorm import Normalizer

nz = Normalizer(lang="en", backend="mfr",
                backend_config={"normdict_paths": {"en": "dicts/en.normdict.json"}})
result = nz.normalize("u r late, wanna go?")
print(result.text)                   # you are late, want to go?
for tok in result.edits():           # only the tokens that changed
    print(tok.raw, "->", tok.output, tok.op.value)
# u -> you SUB
# r -> are SUB
# wanna -> want to SPLIT
```

### CLI

```bash
printf 'normdict_dir: dicts\n' > mfr.yaml
printf 'u r late\nwanna go?\n' > posts.txt
mlnorm normalize --lang en --backend mfr --backend-config mfr.yaml --input posts.txt
# you are late
# want to go?
```

`--backend-config` reads YAML, which needs PyYAML: the `llm` and `llm-huggingface` extras install it, and for other backends the `yaml` extra does (`huggingface_hub`, a core dependency, currently installs it too). `mlnorm --help` lists the other commands: `normalize-tokens` and `normalize-dataset` for pre-tokenized data and datasets, `evaluate` and `compare` for scoring, `dict-build`, `dict-verify` and `mfr-build` for dictionaries, `download` for UFAL checkpoints, and `resources` to list and verify installed resources.

## Backends and resources

- **MFR** (core). Most-frequent-replacement lookup in a normalization dictionary (`*.normdict.json`). MLNorm 0.1 ships no dictionary and downloads none: build your own from annotated `.norm` data with `mlnorm dict-build`, as in the [quick start](#quick-start-offline), and select it with `normdict_paths` or `normdict_dir` in the backend configuration. Without one, the backend stops with a message naming these options. Ready-made dictionaries are planned for a later release. For independent MultiLexNorm++ test evaluation, build the dictionary from the train/dev splits only (the default), verify it with `mlnorm dict-verify --strict --require-eval-independent`, and select each file explicitly with `normdict_paths` and `require_eval_independence: true`.
- **UFAL** (`ufal` extra). ByT5 checkpoints listed under [Language profiles](#language-profiles), with their verification status, at pinned revisions, downloaded from the Hugging Face Hub on first use and cached. To run offline, fetch them first, e.g. `mlnorm download --backend ufal --lang en`; it fetches only the checkpoints the profiles enable. A checkpoint runs only with the convention declared for its exact revision (how whitespace sits around the input's sentinel tokens, the target format, and the model's `<extra_id_0>` ID); nothing is inferred from the checkpoint's files. For a checkpoint mlnorm declares none for — a local directory given through `model_map`, another revision, or a profile marked "Convention pending" — state it in the backend configuration: `compatibility_map: {<checkpoint>: {whitespace: ..., target_format: ..., sentinel_id_0_model: ..., revision: ...}}`, where `revision` is the full commit SHA the declaration holds for (a branch or tag such as `main` is refused; no `revision` for a local directory). Lockfile pins must be commit SHAs too. A declaration that contradicts a shipped one is refused unless `allow_convention_override: true` is set, which the run manifest records.
- **LLM** (`llm` extra). OpenAI-compatible chat APIs, including local servers. The configuration names `provider` and `model`. The default token mode answers each token slot by address and fails a run with unanswered slots rather than copying them; it needs the model's `context_window_tokens` and `max_output_tokens` (the `huggingface` provider reads them from the model), checked before any input is read. `mode: string` (whole-sentence rewrite) is opt-in. The API key comes from the provider's environment variable (e.g. `OPENAI_API_KEY`) or an `api_key_file`; never commit a key. `provider: openai` sends to `https://api.openai.com/v1` unless `endpoint` names another server (`OPENAI_BASE_URL` is not read); `provider: local` needs `endpoint`, the URL of its OpenAI-compatible server (e.g. `http://127.0.0.1:8000/v1`). With `MLNORM_NETWORK_POLICY=offline` or `explicit`, only an endpoint whose host is `localhost` or a loopback IP is called. A loopback endpoint is always called directly: proxy variables (`HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY`) are not used for it and a redirect fails the call instead of being followed. An `endpoint` that carries credentials (`user:password@host`, or a query parameter such as `api_key=` or `sig=`) is refused, because URLs reach HTTP logs and run records; `normalize-tokens` checkpoints never record a key, also not one given to an LLM stage of a cascade. The CLI takes LLM settings through `--backend-config`; the `llm` extra installs the PyYAML it reads with, so no separate `yaml` extra is needed.
- **Cascade** (core). Runs backends in order, e.g. a confident MFR lookup first and another backend for the rest.

Network access for checkpoints follows `MLNORM_NETWORK_POLICY`: `auto` (default) downloads them on first use, `explicit` allows only explicit downloads such as `mlnorm download --backend ufal`, and `offline` never uses the network. The managed data resources (`normdict`, `wortschatz`, `hunspell`, `dict`, `multilexnorm++`) are not provided in 0.1 and are never downloaded, whatever the policy; `mlnorm download --resource` and `--all` say so and exit with status 1. A copy already installed (in `MLNORM_RESOURCES_DIR` if set, otherwise the Hugging Face cache) is still used, and `mlnorm resources list` shows what is installed.

## Building the general-purpose dictionaries (maintainers)

Two scripts in a checkout of the repository prepare a `normdict` resource. They are neither installed with the package nor included in its source distribution, and every location is chosen by the caller; relative paths are resolved from the directory the command runs in. No such resource is published for 0.1, and mlnorm does not download one until a release provides it.

For the general-purpose resource, use the official corpus mapped to MLNorm language codes. The example below assumes that the test annotations and vocabulary inputs have been cleared for redistribution. Include them explicitly and record the sources and splits for each dictionary.

```bash
# 1. Hunspell word lists into a directory you choose. Each set gets SOURCE.json
#    with the upstream repository and commit. Exit status 1 if any set failed.
bash scripts/download_hunspell.sh --dest work/hunspell        # add --include-ja for ja

# 2. Stage the general-purpose dictionaries with context_free_v1.
python scripts/rebuild_normdicts.py \
    --data-dir work/multilexnorm++ \
    --include-test \
    --wortschatz-dir work/wortschatz --hunspell-dir work/hunspell \
    --allow-missing-vocab iden,trde \
    --output build/normdict --report build/normdict-report.json

# 3. Verify the staged artifacts before publishing them.
mlnorm dict-verify build/normdict --strict
```

- `rebuild_normdicts.py` defaults to `train,dev` and `context_free_v1`. For benchmark evaluation, start a fresh build in a separate output directory and omit `--include-test`. The build records the observation policy and actual input splits in provenance.
- Each language needs at least one valid word from a given Wortschatz or Hunspell source; a file that holds no valid word does not count. `--allow-missing-vocab` names the languages of the build that legitimately have none (`iden` and `trde` in MultiLexNorm++); any other language without vocabulary fails, and a source that was given but cannot be read fails in every case.
- `--dry-run` builds and reports without writing an artifact (a `--report` is still written). Use `--compare-to` with the current artifact directory to report deltas.
- `download_hunspell.sh` copies the upstream license and readme files it finds next to each pair, but does not review them: check each set's terms before redistributing it. The Japanese set has no declared license.

## Running Tests

The tests live in the repository only: they are not part of the installed package or of its source distribution, so run them from a checkout.

```bash
cd mlnorm
python -m pip install -e '.[dev,auto,ufal,llm,yaml]'
MLNORM_NETWORK_POLICY=offline HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 pytest tests/
```

The suite runs offline and needs no corpus, checkpoint or installed resource. A test that needs an optional extra is skipped with the extra to install named in the reason; with fewer extras installed, the rest of the suite still runs. Treat such skips as missing evidence, not as passes.

A few UFAL tests compare against the real pinned ByT5 tokenizers. Without them in the local Hugging Face cache, these tests are skipped ("tokenizer not available offline"); to run them, fetch the pinned tokenizers into the cache in a separate, explicit step.

## License

MIT — see [LICENSE](LICENSE).
