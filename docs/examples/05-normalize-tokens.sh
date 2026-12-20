cat > posts.tokens.jsonl <<'JSONL'
{"sentence_idx": 0, "tokens": ["u", "r", "late"], "source": "forum"}
{"sentence_idx": 1, "tokens": ["wanna", "go", "?"]}
JSONL

mlnorm normalize-tokens --lang en --backend mfr --backend-config mfr.yaml \
    --input posts.tokens.jsonl --output posts.norm.jsonl --require-ids
cat posts.norm.jsonl
