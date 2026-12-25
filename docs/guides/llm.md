# LLM backend

**Status: Supported in token mode**, with the `openai` and `local` providers,
for all 17 language profiles.

The LLM backend asks a large language model to normalize each token **slot** by
its address, behind an OpenAI-compatible API. A run with unanswered slots fails
instead of copying them. Raw text works too: `normalize` tokenizes first, then
asks for each token.

```console
$ python -m pip install 'mlnorm-kit[llm]'
```

:::{warning}
Every request sends your text to the configured endpoint. With a paid API, each
request is billed, retries and recovery requests included. Try a small sample
first.
:::

:::{note}
The examples on this page need a model behind an endpoint. They were not run
when these pages were built, and no output is shown for them.
:::

## Not supported in 0.1

- **String mode and document context**: `mode: string`, `--document`,
  `Normalizer.normalize_document`, `Normalizer.document_session`.
- **The `anthropic` and `huggingface` providers** and the `llm-huggingface`
  extra. They have not been verified against the real SDKs.

Only token mode with `provider: openai` or `provider: local` is covered here.
Token mode is the default.

## Configuration

The command line reads LLM settings **only** from a YAML file given with
`--backend-config`; the Python API takes the same keys as `backend_config`.

Required:

- `provider`: `openai` or `local`;
- `model`: the model ID your endpoint serves;
- `context_window_tokens` and `max_output_tokens`: the model's limits. They are
  checked before any input is read. Set them to what your endpoint actually
  serves; no limit is assumed.
- `endpoint`: required for `provider: local`.

### A local OpenAI-compatible server

This example uses Ollama. The settings are those of a configuration verified for
MLNorm 0.1 with a Qwen2.5 7B Instruct model served with an 8192-token context:

```console
$ printf 'FROM qwen2.5:7b-instruct-q4_K_M\nPARAMETER num_ctx 8192\n' > Modelfile
$ ollama create qwen25-7b:ctx8192 -f Modelfile
```

```yaml
# llm-local.yaml (contains no credential)
provider: local
endpoint: http://127.0.0.1:11434/v1   # required for provider: local
model: "qwen25-7b:ctx8192"
context_window_tokens: 8192           # the context the server gives the model (Ollama: num_ctx)
max_output_tokens: 1024
structured_output: json_schema        # opt-in for local servers that accept JSON Schema
scoring: none
seed: null
prompt_overhead_tokens: 128
```

```console
$ export OPENAI_API_KEY=ollama   # the OpenAI client needs a key; Ollama ignores its value
$ mlnorm normalize-tokens --lang en --backend llm --backend-config llm-local.yaml \
      --input posts.tokens.jsonl --output posts.llm.jsonl
```

Other servers with an OpenAI-compatible API may work with `provider: local`, but
only the configuration above is described as verified for 0.1. Enable
`structured_output: json_schema` only for a server that accepts JSON Schema.

### The OpenAI API

`provider: openai` sends requests to `https://api.openai.com/v1` unless
`endpoint` names another server. The `OPENAI_BASE_URL` environment variable is
not read.

```yaml
# llm-openai.yaml
provider: openai
model: <model id>
context_window_tokens: <the model's context window>
max_output_tokens: <the model's output limit>
structured_output: json_schema
scoring: none
```

Replace the placeholders with the values for the model you use.

### From Python

```python
from mlnorm import Normalizer

nz = Normalizer(lang="en", backend="llm", backend_config={
    "provider": "local",
    "endpoint": "http://127.0.0.1:11434/v1",
    "model": "qwen25-7b:ctx8192",
    "context_window_tokens": 8192,
    "max_output_tokens": 1024,
    "structured_output": "json_schema",
    "scoring": "none",
})
nz.check_requirements(force_token_mode=True)   # fails early on a missing setting
normalized, _ = nz.normalize_tokens([["u", "r", "late"]])
```

All keys are listed in [](../reference/configuration.md#llm).

## API keys

Provide the key through the provider's environment variable (`OPENAI_API_KEY`)
or with `api_key_file: <path>` pointing to a file that holds only the key. Never
put a key in a file you share or commit.

- An `endpoint` that carries credentials, such as `user:password@host` or a
  query parameter like `api_key=`, is refused.
- Run manifests, `normalize-tokens` checkpoints and LLM traces never record a key.
- If the provider rejects a request, the CLI shows only the error type and HTTP
  status, never the provider's message (which could echo the key). For 401 and
  403 it adds what to check.

## Token limits and batching

Before any request, MLNorm checks that each request fits the model's limits:
the prompt plus the output must fit `context_window_tokens`, and the output is
capped by `max_output_tokens`. `prompt_overhead_tokens` (default 64) reserves
room for the chat template, which a remote provider does not let MLNorm count.

- `batch_sentences` sets how many sentences share one request. From the
  `Normalizer` and the CLI, `batch_size` / `--batch-size` (default 32) is used
  for it unless the configuration sets `batch_sentences`.
- `concurrency` (default 1) allows parallel requests for independent batches.

## Structured output and validation

- `structured_output: json_schema` asks the provider to constrain the reply with
  a JSON Schema describing one answer per requested slot. It is supported by
  `openai` and opt-in for `local` servers that accept it. A rejected schema
  fails the request.
- Whatever the setting, every token-mode reply is validated: each requested
  slot must be answered exactly once. A reply that is not valid is not used.
- `recovery_retries` (default 1) resends a rejected reply; with
  `recovery_split: true` (default), a multi-sentence request that still fails is
  retried sentence by sentence. A lone sentence that still fails fails the run.
- `max_retries` (default 4) bounds retries of transient transport failures
  (connection errors, timeouts, HTTP 408, 409, 429 and 5xx), first call
  included. Authentication and configuration errors are not retried.
- `timeout_s` (default 60) is the request timeout in seconds.

URLs, @mentions, #hashtags, e-mail addresses, emoji and numbers are not sent as
targets; they are copied (`candidate_source="passthrough"`) unless you set
`enforce_passthrough: false`.

A slot can be deleted (`""`) only with `allow_deletion: true`; otherwise a reply
that asks for a deletion is rejected.

## Scores

`scoring` decides what the `score` of a slot is:

| `scoring` | Score of a slot | `score_kind` |
|---|---|---|
| `logprobs` (default) | One number for the whole reply, the same for every slot the reply changed, and at most about 0.731. A slot left unchanged has 1.0. If any token of the reply has no log-probability, a changed slot has the fixed number 0.5 | `response`; `convention` for the 1.0; `placeholder` for the 0.5 |
| `slot_logprobs` | One number for each slot, from the tokens of its own answer | `slot`; `unavailable` where there is none; `convention` for a slot that does not use an answer of the model |
| `none` | No score. A changed slot has the fixed number 0.5, an unchanged one 1.0 | `placeholder`; `convention` for the 1.0 |

No score is the probability that an answer is correct, and none is calibrated.
The configurations shown above use `scoring: none`.

Abstention with `abstain_below` needs scores from the model. The LLM backend
refuses it with `scoring: none` or a model without log-probabilities, and stops
the run if a reply comes without the scores it needs. It refuses
`abstain_margin` in token mode.

### A score for each slot

**Status: checked with one configuration, otherwise Experimental.**
`scoring: slot_logprobs` works in token mode with `provider: openai` or
`provider: local`, and needs a server that returns the text and the
log-probability of every token.

On December 24, 2026, five short sentences were sent to the OpenAI API with
`gpt-4o-mini-2024-07-18` and `structured_output: none`. All 25 answers got a
score, each score matched a separate calculation from the tokens the API
returned, and a second run from the cache gave the same output and scores. Other
models, local servers, `structured_output: json_schema` and deletions have not
been checked against a real server.

:::{note}
`gpt-4o-mini-2024-07-18` leaves the OpenAI API on January 14, 2027
([OpenAI's schedule](https://developers.openai.com/api/docs/deprecations)). It is
named on this page as the configuration checked in December 2026. After that
date, choose another model whose endpoint returns log-probabilities. MLNorm gets
none from `gpt-6-luna`, the replacement OpenAI lists, and refuses
`slot_logprobs` with it.
:::

:::{warning}
That check covers the calculation, not the usefulness of the scores. 24 of the
25 were above 0.99, so a threshold may separate very little, and whether a lower
score goes with a wrong answer has not been measured. A wrong answer can have a
high score.
:::

The score is `exp(S / n)`:

- `S` is the sum of the log-probabilities of the tokens that cover the answer in
  the model's JSON reply, quotes included;
- `n` is the number of those tokens that hold part of the answer itself.

One token can hold part of the answer, or its closing quote, together with the
JSON punctuation next to it. The whole log-probability of that token is counted.

One unlikely token weighs less in a long answer than in a short one. Do not
compare scores between models, servers or `structured_output` settings: each can
cut the same reply into other tokens or report other log-probabilities. The same
holds for a `temperature` other than the default 0.

Choose thresholds again when you change `scoring`. With `slot_logprobs`, an
unchanged slot has the model's score instead of 1.0, and a slot without a score
never meets a threshold, so `abstain_below` puts its input back.

### Reading the scores

Read `score_kind` before `score`: the 0.0 of an `unavailable` slot is only a
filler, not a low score.

```python
from mlnorm import Normalizer

# May call the OpenAI API; the key is read from OPENAI_API_KEY.
nz = Normalizer("en", backend="llm", backend_config={
    "provider": "openai",
    "model": "gpt-4o-mini-2024-07-18",
    "context_window_tokens": 128000,
    "max_output_tokens": 16384,
    "scoring": "slot_logprobs",
    "cache_path": "slot-scores.sqlite",
})
for token in nz.normalize("u wanna go").tokens:
    if token.score_kind == "unavailable":
        print(token.raw, "->", token.output, "(no score)")
    else:
        print(token.raw, "->", token.output, round(token.score, 3), token.score_kind)
```

`normalize_tokens()` and `mlnorm normalize --format jsonl --alignment` write
`score_kind` next to `score` in each per-token record, with `slot_logprobs` only.

### Reading scores from a trace

The output of `mlnorm normalize-tokens` holds no scores. Its `--manifest FILE`
counts the slots by kind (`slot_scores`), and `--llm-trace-dir NEW_DIR` records
the score of each slot. Here `llm-slots.yaml` is your LLM configuration with
`scoring: slot_logprobs`:

```console
$ mlnorm normalize-tokens --lang en --backend llm --backend-config llm-slots.yaml \
      --input posts.tokens.jsonl --output posts.llm.jsonl --llm-trace-dir trace
```

`trace/events.jsonl` holds one JSON object per line. An event of kind
`prediction` has the slots of one sentence:

```python
import json

with open("trace/events.jsonl", encoding="utf-8") as f:
    for event in map(json.loads, f):
        if event["kind"] != "prediction":
            continue
        for slot in event["slots"]:
            if slot["score_kind"] == "convention":
                continue
            detail = slot["answer_score"]
            print(event["sid"], slot["id"], slot["answer"], detail["score"], detail["reason"])
```

`score` and `score_kind` in the trace are those before abstention.
`answer_score` shows how the score was made: the sum, the number of content
tokens and the log-probability of every token, or the `reason` there is none:

| `reason` | Meaning |
|---|---|
| `token_text_mismatch` | The tokens the server reported do not spell its reply. Concerns every slot of the reply |
| `literal_not_located` | The answer was not found at the slot's place in the reply |
| `shared_with_other_value` | One token holds this answer and part of another value |
| `logprob_not_reported` | A token of the answer has no usable log-probability |
| `no_content_token` | No token holds part of the answer |

## Cache

Completed responses are cached by default in `.mlnorm_llm_cache.sqlite` in the
working directory (`cache_path` changes it), so a repeated identical request is
answered from the cache instead of the API. The cache holds the model's output.
Set `cache: none` to turn it off. Rejected responses are never cached.

`scoring: slot_logprobs` does not use replies cached by an earlier version or
with another `scoring`, so its first run sends the requests again. It keeps its
replies in a table of their own in the same file, with the log-probability of
every token (roughly 30 bytes more per token). Give it a `cache_path` of its own
if the existing file must not change.

## Network

Under `MLNORM_NETWORK_POLICY=offline` or `explicit`, only an endpoint whose host
is `localhost` or a loopback IP is called. `0.0.0.0` is not a loopback host, so
reach a server listening on all interfaces at `http://127.0.0.1:<port>`. A
loopback endpoint is always called directly: proxy variables are not used for
it, and a redirect fails the call instead of being followed.

## Tracing

`normalize-tokens --llm-trace-dir NEW_DIR` records every request, raw response
and decision of a run, for debugging. The directory must be new or empty. It
holds `trace.json` and `events.jsonl`. The trace holds your text and the model's
output, but no credentials.

## Output quality

Quality depends on the model you choose. Passing the structural checks means
every slot was answered, not that every answer is right; an LLM can, for
example, rewrite a word into another script. The model's answers are returned in
Unicode NFC form. Review a sample of the output for your language before relying
on it.

No model or provider is listed as verified in these pages beyond what they and
the release notes state. A provider with an OpenAI-compatible API is not verified
because of that compatibility alone.
