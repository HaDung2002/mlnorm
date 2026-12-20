from mlnorm import Normalizer

nz = Normalizer(lang="en", backend="mfr",
                backend_config={"normdict_dir": "dicts"})

result = nz.normalize("u  r late!", return_alignment=True)
print(repr(result.text))
print(result.text_source, result.alignment_fidelity)
print(result.provenance_summary())
for tok in result.tokens:
    print(f"{tok.raw!r:8} {tok.output!r:8} {tok.op.value:6} "
          f"score={tok.score} source={tok.candidate_source}")
for span in result.alignment:
    print(span.src_start, span.src_end, "->", span.out_start, span.out_end,
          span.op.value)

# One fused backend call for the whole batch; results keep input order.
print([r.text for r in nz.normalize_batch(["u r late", "", "wanna go?"])])
