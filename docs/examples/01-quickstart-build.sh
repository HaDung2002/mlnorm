# Annotated data in the MultiLexNorm format: one "raw<TAB>normalized" pair
# per line, a blank line between sentences.
printf 'u\tyou\nr\tare\nlate\tlate\n\nwanna\twant to\ngo\tgo\n\n' > train.norm

# Build an English dictionary from it, then check the result.
mlnorm dict-build --lang en --sources multilexnorm --train train.norm \
    --observation-policy context_free_v1 --output dicts/en.normdict.json
mlnorm dict-verify dicts --strict
