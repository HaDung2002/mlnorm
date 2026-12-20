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

`scoring: logprobs` (the default) derives a score from the provider's
log-probabilities where the provider returns them. With `scoring: none`, or a
provider that returns none, every prediction carries the placeholder score 0.5,
which is not a confidence. For that reason the LLM backend refuses
`abstain_below` without real model scores, and refuses `abstain_margin` in
token mode. The README's verified configurations use `scoring: none`.

## Cache

Completed responses are cached by default in `.mlnorm_llm_cache.sqlite` in the
working directory (`cache_path` changes it), so a repeated identical request is
answered from the cache instead of the API. The cache holds the model's output.
Set `cache: none` to turn it off. Rejected responses are never cached.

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

No model or provider is listed as verified in these pages beyond what the
release notes state. A provider with an OpenAI-compatible API is not verified
because of that compatibility alone.
