from mlnorm import Normalizer, normalize_tokens_file

nz = Normalizer(lang="en", backend="mfr",
                backend_config={"normdict_dir": "dicts"})

normalized, records = nz.normalize_tokens(
    [["u", "r", "late"], ["wanna", "go", "?"]],
    sentence_ids=[10, 11],
)
print(normalized)
print(records[0]["sentence_id"], records[0]["tokens"][0])

# The same contract for a JSONL file (written by 05-normalize-tokens.sh).
n = normalize_tokens_file(nz, "posts.tokens.jsonl", "posts.api.jsonl",
                          require_ids=True)
print(n, "records")
print(open("posts.api.jsonl", encoding="utf-8").read(), end="")
