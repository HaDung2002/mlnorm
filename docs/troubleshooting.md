# Troubleshooting

The command-line tools print one `error:` line and exit with a non-zero status
when a run cannot start or fails. Problems with the configuration or the
installation are reported before any input is read. In Python, the same
problems are raised as exceptions; call
{py:meth}`Normalizer.check_requirements() <mlnorm.Normalizer.check_requirements>`
to get them before you start a long job.

The messages below were produced by MLNorm 0.1.2. Paths and names in them
depend on your run.

## Missing extra

```text
error: The UFAL backend requires torch and transformers. Install them with: pip install mlnorm-kit[ufal]
```

Python raises `ImportError` with the same message. Install the extra named in
the message. Other cases:

| Message mentions | Install |
|---|---|
| `torch and transformers` | `mlnorm-kit[ufal]` |
| `openai` | `mlnorm-kit[llm]` |
| PyYAML, `--backend-config` | `mlnorm-kit[yaml]` (or `[llm]`) |
| `pythainlp` (raw Thai) | `mlnorm-kit[thai]`, or use token slots |
| `fugashi` or `sudachipy` (raw Japanese) | `mlnorm-kit[japanese]` or `[japanese-sudachi]`, or use token slots |
| `langdetect` (`lang="auto"`) | `mlnorm-kit[auto]`, or pass the language |

If you installed from a checkout or wheel, install the extra from there
(`'.[ufal]'`).

## No dictionary for MFR

```text
error: No MFR table or NormDict found for language 'en'. Point the backend at your own dictionary with normdict_paths or normdict_dir (or table_paths/table_dir) in its configuration; build one from annotated .norm data with: mlnorm dict-build --lang en --sources multilexnorm --train /path/to/train.norm --output en.normdict.json (or --data-dir DIR holding en/train.norm). This release provides no ready-made dictionaries; they are planned for a later release.
```

Python raises `FileNotFoundError`. MLNorm 0.1 ships no dictionary: build one
([MFR guide](guides/mfr.md)) and pass it with `normdict_paths` or
`normdict_dir`. With `normdict_dir`, the file must be named
`<lang>.normdict.json`.

## No backend, unknown backend, unknown language

```text
TypeError: Normalizer.__init__() missing 1 required keyword-only argument: 'backend'
ValueError: Unknown backend: 'foo'. Available: cascade, llm, mfr, ufal.
error: Unsupported language 'xx'. Supported: en, es, hr, da, de, it, nl, sl, sr, tr, iden, trde, id, vi, ja, ko, th
```

Every `Normalizer` and every normalization command needs a language and a
backend. There is no default backend. Language codes are listed in
[](reference/languages.md).

## UFAL: checkpoint convention not declared

A UFAL checkpoint runs only with a declared convention for its exact revision.
You will see a convention error (`UfalConventionError`, a `ValueError`) when:

- you run `ja`, `ko` or `th` without a `compatibility_map` entry;
- you use a local checkpoint directory, or another revision, without declaring
  its convention;
- a `compatibility_map` entry leaves out one of `whitespace`, `target_format`,
  `sentinel_id_0_model`;
- its `revision` is a branch or tag (such as `main`) instead of a full commit SHA;
- it contradicts a convention MLNorm ships, without `allow_convention_override: true`.

The message names what is missing. See [UFAL conventions](guides/ufal.md#conventions).

## UFAL: checkpoint not in the cache

Under `MLNORM_NETWORK_POLICY=offline` (or `explicit`), a checkpoint that was
never downloaded cannot be loaded. Run once with network access, or fetch the
default checkpoints with `mlnorm download --backend ufal --lang ...`. The `id`,
`vi`, `ja`, `ko`, `th` checkpoints are only fetched on first use.

## `resources verify` exits with status 1

This is expected for a cached UFAL checkpoint in 0.1.2: it is reported as
`unverified` because MLNorm records no hashes for UFAL checkpoints, and the
command exits with 0 only when every entry is `verified`. `unverified` does not
mean that the weight files were checked ([details](guides/resources.md#what-resources-verify-reports)).

`mlnorm download --resource ...` and `--all` also exit with status 1: managed
data resources are not provided in 0.1.

## LLM: missing settings

```text
error: LLM configuration needs provider and model (e.g. provider: openai and model: <model id>), in backend_config or the --backend-config YAML; missing or empty: provider, model.
```

```text
error: provider 'local' needs an explicit endpoint: the URL of the OpenAI-compatible server, e.g. endpoint: http://127.0.0.1:8000/v1 for one on this machine. There is no default, so a run never sends text to a server it was not told about. Use provider 'openai' (no endpoint) for the OpenAI API.
```

## LLM: token limits

```text
error: llm token mode needs the limits of model 'm' (provider 'local') to budget its requests, but context_window_tokens and max_output_tokens are not known. Set context_window_tokens and max_output_tokens in the LLM config (backend_config, or the --backend-config YAML) from the model's documentation or provider metadata; no limit is assumed.
```

Set both limits to what your endpoint actually serves. If a request still cannot
fit (for example a very long sentence), reduce `batch_sentences` /
`--batch-size`, or raise `context_window_tokens` / `max_output_tokens` only if
the server really allows it. `prompt_overhead_tokens` reserves room for the chat
template.

## LLM: credentials

```text
error: The LLM endpoint contains credentials (user info before the host, as in user:password@host). [...]
```

Remove the credentials from `endpoint` and pass the key with `OPENAI_API_KEY`
or `api_key_file`. When the provider rejects a request, the CLI shows the error
type and HTTP status only; for 401 it adds that the provider rejected the
credentials, for 403 that the key may not be allowed to use this model or
endpoint.

## LLM: invalid responses

Every token-mode reply is validated: each requested slot must be answered
exactly once. A reply that fails validation is not used and not cached. MLNorm
resends it (`recovery_retries`), then tries the sentences of a multi-sentence
request one by one (`recovery_split`). If a sentence still gets no valid answer,
the run fails, and no output file is written.

What helps:

- use `structured_output: json_schema` with a provider or server that supports it;
- send fewer sentences per request (`batch_sentences`);
- check the model's limits;
- record a trace with `--llm-trace-dir NEW_DIR` and inspect the raw responses;
- use `--checkpoint`, so the batches that succeeded are not requested again
  after you fix the cause.

Transient transport errors (timeouts, HTTP 429 and 5xx) are retried up to
`max_retries` times.

## LLM: no scores

```text
error: llm: scoring='slot_logprobs' is configured, but provider OpenAIProvider does not report the log-probability of each token for model 'gpt-6-luna'. Use scoring: none, or a model whose endpoint returns log-probabilities.
error: llm: scoring='slot_logprobs' is configured, but the response for sid=0 slots 0-3 (3 target(s)) carried no log-probabilities. The endpoint may not support them for this model; use scoring: none to run without scores.
error: llm: abstain_below is set, but the response for sid=0 slots 0-3 (3 target(s)) carried no logprobs, or not for every token; its predictions cannot be scored.
```

The model or the server does not return the log-probabilities that the setting
needs. The first error comes before any request; the other two after a request
whose reply is neither used nor cached. Choose a model whose endpoint returns
them, or set `scoring: none` and remove `abstain_below`
([](guides/llm.md#scores)).

If a run succeeds but slots are `unavailable`, record a trace and read the
`reason` ([](guides/llm.md#reading-scores-from-a-trace)).

## LLM: unsupported settings

The `anthropic` and `huggingface` providers, `mode: string`, `--document` and
several prompting fields (`shots`, `prompt_pack`, `hints`, ...) are not
supported in 0.1. A prompting field set to a non-default value raises
`NotImplementedError`.

## Token-slot input errors

```text
error: noid.tokens.jsonl:1: record has no 'sentence_idx'. This workflow addresses predictions by (file, sentence_idx, slot_index), so ids must come from the input rather than being synthesised.
error: back.tokens.jsonl:2: sentence_idx 1 goes backwards after 3. Output would not follow input order; pass order='sentence-idx' to sort deliberately.
```

Each record must be a JSON object with a `tokens` list of strings; with
`--require-ids`, it must also have an integer `sentence_idx`. Duplicate ids are
always an error. The message names the file and line.

## A resume is refused

`--resume-checkpoint` verifies the old checkpoint against the input, the output
path, the options and the backend settings. If any of them changed, or the file
is damaged, the run fails before inference. Start a new run with a new
`--checkpoint`, or restore the original settings. Checkpoints written by
development versions before 0.1 cannot be resumed.

## The run succeeded, but the output looks wrong

A successful run means that every slot was answered and the output has the right
structure; it does not mean that the normalization is right for your language.
See [](guides/input-output.md#a-run-that-succeeds-is-not-the-same-as-a-correct-normalization).

- MFR copies every token it has no entry for: check the dictionary's coverage.
- Raw text in `ja`, `ko`, `th` is experimental: prefer token slots.
- Review a sample, or score against gold data with `mlnorm evaluate`.

## `mlnorm normalize` failed and the output file is missing or old

This is intended: `--output FILE` is replaced only after the whole result has been
written ([details](guides/input-output.md#the-output-file)). Fix the cause of the
error and run the command again. If only `--manifest` could not be written, `FILE`
already holds the new output.

- A `PermissionError` that names a file like `.FILE.k3x9q2ab.tmp` means that the
  directory of `FILE` does not allow new files. Write to another directory.
- A file with such a name that stays behind comes from a run that was killed. You
  can delete it when no `mlnorm normalize` is writing to that directory.

## Exit status

| Status | Seen when |
|---|---|
| 0 | The command succeeded |
| 1 | The run failed (for example no MFR dictionary, a missing input file, a token-slot record error, a failed LLM request), or a check reported a problem (`dict-verify`, `resources verify`, `download --resource`) |
| 2 | Invalid arguments or configuration, a missing extra, or an unsupported language or backend, reported before the run starts |

A few failures in 0.1.2, such as a missing `--input` file for `mlnorm normalize`
or a missing path for `dict-verify`, print a Python traceback instead of a
one-line `error:` message. The last line of the traceback names the problem.
