# Backend configuration

Backend settings are passed the same way for all backends:

- **Python**: `Normalizer(..., backend_config={...})`;
- **Command line**: a YAML file given with `--backend-config FILE` (needs the
  `yaml` or `llm` extra). The file's top level must be a mapping.

```yaml
# mfr.yaml
normdict_dir: dicts
```

```python
Normalizer(lang="en", backend="mfr", backend_config={"normdict_dir": "dicts"})
```

The tables below list the settings that MLNorm 0.1.2 documents. The backends
accept a few more keys, which are left out here because they belong to features
outside the supported scope or are not described in the release; their
behaviour may change.

Never put credentials in these files. See [API keys](../guides/llm.md#api-keys).

## MFR

| Key | Type | Default | Meaning |
|---|---|---|---|
| `normdict_paths` | mapping lang → path | — | One dictionary file per language. Wins over every other source |
| `normdict_dir` | path | — | A directory holding `<lang>.normdict.json` files |
| `table_paths`, `table_dir` | mapping / path | — | Tables in the older format written by `mlnorm mfr-build` |
| `require_provenance` | bool | `false` | Refuse a dictionary whose build provenance is missing or fails |
| `require_eval_independence` | bool | `false` | Refuse a dictionary that counted a held-out split |
| `require_observation_policy` | string | none | Refuse a dictionary not built entirely under this policy (`context_free_v1` or `independent`) |
| `empty_target_policy` | `allow` / `copy` | `allow` | `copy` never emits a deletion: the token is kept |

Without `normdict_paths`, `normdict_dir` or a table, MFR uses a dictionary
already installed under `MLNORM_RESOURCES_DIR` or in the Hugging Face cache, and
otherwise stops with an error. See [](../guides/mfr.md).

## UFAL

| Key | Type | Default | Meaning |
|---|---|---|---|
| `model_map` | mapping lang → checkpoint | — | Use this checkpoint (Hub repo id or local directory) for the language. Python: also the `model_map=` argument; CLI: `--model-path` |
| `compatibility_map` | mapping checkpoint → declaration | — | Declare the convention of a checkpoint: `whitespace` (`spaced`/`legacy`), `target_format` (`plain`/`span`), `sentinel_id_0_model` (integer) and, for a Hub checkpoint, `revision` (full commit SHA). Required for `ja`, `ko`, `th` |
| `allow_convention_override` | bool | `false` | Let a declaration replace a shipped one (experiments only; recorded in the manifest) |
| `device` | string | auto | `cpu`, `cuda`, ... |
| `batch_size` | int | 32 | Inference batch size |
| `cache_dir` | path | Hugging Face cache | Where checkpoints are downloaded |
| `context_policy` | string | none | `bounded_target_window_v1` splits over-long sentences into one bounded window per token; needs `max_encoded_length` |
| `max_encoded_length` | int | none | Window limit in ByT5 input IDs (about one per UTF-8 byte) |
| `generation_failures` | `fail` / `record` | `fail` | `record` keeps the raw token for a slot whose generation failed and marks it in `slot_status` |

In Python, `device`, `batch_size`, `model_map` and `cache_dir` can also be given
as `Normalizer` arguments; a value in `backend_config` wins. `enhance` and the
dictionary-validation keys (`dict_validation`, `dict_path`, `freq_path`,
`lambda_freq`, `oov_penalty`) are **experimental** or **not supported in 0.1**.

```yaml
# ufal-ja.yaml
compatibility_map:
  hadung1802/ufal-ja:
    revision: 187d13482f876be31cff1e75c8d34de0a0749e3e
    whitespace: spaced
    target_format: plain
    sentinel_id_0_model: 259
context_policy: bounded_target_window_v1
max_encoded_length: 384
```

See [](../guides/ufal.md).

## LLM

Token mode with `provider: openai` or `provider: local` only.

### Required

| Key | Type | Meaning |
|---|---|---|
| `provider` | `openai` / `local` | `anthropic` and `huggingface` are **not supported in 0.1** |
| `model` | string | The model ID |
| `endpoint` | URL | Required for `local`. For `openai`, defaults to `https://api.openai.com/v1`. Must not contain credentials |
| `context_window_tokens` | int | The model's context window, as served |
| `max_output_tokens` | int | The model's output limit |

### Credentials

| Key | Meaning |
|---|---|
| `api_key_file` | Path to a file that holds the key |
| (environment) | `OPENAI_API_KEY`, read when no key is configured |

The configuration also accepts `api_key` with the key itself. Avoid it: it puts
the secret in the file.

### Requests and output

| Key | Default | Meaning |
|---|---|---|
| `structured_output` | `none` | `json_schema` constrains replies with a JSON Schema (`openai`; opt-in for `local` servers that support it) |
| `structured_output_exact_count` | `true` | With `json_schema`: pin the number of items to the number of targets |
| `scoring` | `logprobs` | `logprobs`, `none`, or `slot_logprobs` for a score per slot (checked with one configuration, otherwise **experimental**); see [Scores](../guides/llm.md#scores) |
| `temperature` | `0.0` | Sampling temperature |
| `seed` | `0` | Sampling seed; `null` for none |
| `prompt_overhead_tokens` | `64` | Tokens reserved for the chat template |
| `batch_sentences` | `16`; from `Normalizer`/CLI, `batch_size` (32) | Sentences per request |
| `concurrency` | `1` | Parallel requests for independent batches |
| `enforce_passthrough` | `true` | Never send identifiers, emoji and numbers as targets |
| `allow_deletion` | `false` | Allow the model to delete a slot (output `""`) |
| `token_max_edit_ratio` | none | Optional per-token edit guard |
| `abstain_below` | none | Abstention threshold; the `Normalizer`/CLI value takes precedence. Needs real model scores |

### Robustness and cost

| Key | Default | Meaning |
|---|---|---|
| `max_retries` | `4` | Provider calls per request on transient errors, first call included |
| `recovery_retries` | `1` | Resends of a reply that failed validation |
| `recovery_split` | `true` | Then retry a multi-sentence request sentence by sentence |
| `timeout_s` | `60.0` | Request timeout in seconds |
| `cache` | `sqlite` | `sqlite` or `none` |
| `cache_path` | `.mlnorm_llm_cache.sqlite` | The response cache file |

### Not supported in 0.1

`mode: string` and its settings (`on_reject`, `max_len_ratio`,
`max_edit_ratio` as a string-mode guard), the `device` and `torch_dtype` keys of
the `huggingface` provider, and the prompting fields `shots`, `prompt_pack`,
`hints`, `detector_model`, `self_consistency_k`, `bridge`, `external_aligner`,
`sem_floor`. A prompting field set to a non-default value raises
`NotImplementedError`.

```yaml
# llm-local.yaml
provider: local
endpoint: http://127.0.0.1:11434/v1
model: "qwen25-7b:ctx8192"
context_window_tokens: 8192
max_output_tokens: 1024
structured_output: json_schema
scoring: none
seed: null
prompt_overhead_tokens: 128
```

See [](../guides/llm.md).

## Environment variables

| Variable | Meaning |
|---|---|
| `MLNORM_NETWORK_POLICY` | `auto` (default), `explicit` or `offline`; see [](../guides/resources.md) |
| `MLNORM_RESOURCES_DIR` | Where installed data resources are looked up |
| `OPENAI_API_KEY` | API key for the `openai` and `local` providers |
| `HF_HOME`, `HF_HUB_OFFLINE` | Standard Hugging Face settings for the checkpoint cache |
