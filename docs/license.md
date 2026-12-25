# License and third-party resources

## MLNorm

MLNorm's own code is released under the
[MIT License](https://github.com/HaDung2002/mlnorm/blob/v0.1.2/LICENSE). The
MIT License covers MLNorm's code only. It does not extend to the third-party
code, models and data named below, whose terms are set by their owners.

## Models and data

MLNorm does not bundle model weights or datasets. The resources below are
downloaded from their publishers or provided by you. This table repeats what
the release README states; it is not legal advice, and it says nothing beyond
those statements about whether you may redistribute anything.

| Resource | Used by | Source | License, as stated in the README |
|---|---|---|---|
| ÚFAL MultiLexNorm 2021 ByT5 checkpoints (`ufal/byt5-small-multilexnorm2021-*`, 12 checkpoints) | UFAL backend, default checkpoints | Hugging Face Hub, published by ÚFAL | Apache-2.0, as declared by their model cards at the pinned revisions. The cards ask users to cite Samuel & Straka (2021). |
| MLNorm fine-tuned checkpoints (`hadung1802/ufal-{id,vi,ja,ko,th}`) | UFAL backend (`id`, `vi`, `ja`, `ko`, `th`) | Hugging Face Hub. Fine-tuned by the MLNorm authors on MultiLexNorm++ training data | Licensing information for these checkpoints will be published later. |
| `google/byt5-small` tokenizer | UFAL backend, only when a checkpoint's own tokenizer files cannot be loaded | Hugging Face Hub | Apache-2.0, as declared by its model card |
| Annotated data, dictionaries and vocabulary lists (e.g. MultiLexNorm, Wortschatz, Hunspell) | MFR dictionaries, evaluation | Provided by you | Their publishers' terms; check them before redistributing anything built from them |
| LLM models | LLM backend | Chosen and accessed by you | The model provider's terms |

A dictionary you build is derived from its sources: check each source's terms
before redistributing it. The repository's Hunspell download script copies the
upstream licence and readme files it finds but does not review them, and the
Japanese set has no declared licence.

## Code adapted from ÚFAL

Parts of MLNorm's evaluation, postprocessing and UFAL inference code are
adapted from the code of the ÚFAL MultiLexNorm 2021 system by David Samuel and
Milan Straka ([ufal/multilexnorm2021](https://github.com/ufal/multilexnorm2021)).
The Apache-2.0 declaration in the table above is for the model checkpoints, not
for that code. Python dependencies are installed separately under their own
licences.

## Citing

If you use the ÚFAL checkpoints, their model cards ask you to cite Samuel &
Straka (2021). The MLNorm repository does not publish a citation for MLNorm
itself in 0.1.2.
