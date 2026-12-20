from mlnorm import Normalizer

nz = Normalizer(
    lang="en",
    backend="mfr",
    backend_config={"normdict_paths": {"en": "dicts/en.normdict.json"}},
)
result = nz.normalize("u r late, wanna go?")
print(result.text)

for tok in result.edits():  # only the tokens that changed
    print(tok.raw, "->", tok.output, tok.op.value)
