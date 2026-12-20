# Language profiles

A language profile sets the tokenizer and casing for a language and names its
UFAL checkpoint. All three backends use the same profiles for tokenization.
Pass the code as `lang=` (Python) or `--lang` (CLI).

| Code | Language | Tokenizer | Lowercase | UFAL checkpoint | UFAL in 0.1 |
|---|---|---|---|---|---|
| `en` | English | whitespace_social | Yes | `ufal/byt5-small-multilexnorm2021-en` | Default |
| `es` | Spanish | whitespace_social | Yes | `ufal/byt5-small-multilexnorm2021-es` | Default |
| `hr` | Croatian | whitespace_social | Yes | `ufal/byt5-small-multilexnorm2021-hr` | Default |
| `da` | Danish | whitespace_social | No | `ufal/byt5-small-multilexnorm2021-da` | Default |
| `de` | German | whitespace_social | No | `ufal/byt5-small-multilexnorm2021-de` | Default |
| `it` | Italian | whitespace_social | No | `ufal/byt5-small-multilexnorm2021-it` | Default |
| `nl` | Dutch | whitespace_social | No | `ufal/byt5-small-multilexnorm2021-nl` | Default |
| `sl` | Slovenian | whitespace_social | Yes | `ufal/byt5-small-multilexnorm2021-sl` | Default |
| `sr` | Serbian | whitespace_social | Yes | `ufal/byt5-small-multilexnorm2021-sr` | Default |
| `tr` | Turkish | whitespace_social | No | `ufal/byt5-small-multilexnorm2021-tr` | Default |
| `iden` | Indonesian-English | whitespace_social | Yes | `ufal/byt5-small-multilexnorm2021-iden` | Default |
| `trde` | Turkish-German | whitespace_social | Yes | `ufal/byt5-small-multilexnorm2021-trde` | Default |
| `id` | Indonesian | whitespace_social | No | [`hadung1802/ufal-id`](https://huggingface.co/hadung1802/ufal-id) | Select the checkpoint |
| `vi` | Vietnamese | whitespace_social | No | [`hadung1802/ufal-vi`](https://huggingface.co/hadung1802/ufal-vi) | Select the checkpoint |
| `ja` | Japanese | ja_sudachi | No | [`hadung1802/ufal-ja`](https://huggingface.co/hadung1802/ufal-ja) | Select the checkpoint and declare its convention |
| `ko` | Korean | ko_eojeol | No | [`hadung1802/ufal-ko`](https://huggingface.co/hadung1802/ufal-ko) | Select the checkpoint and declare its convention |
| `th` | Thai | thai_newmm | No | [`hadung1802/ufal-th`](https://huggingface.co/hadung1802/ufal-th) | Select the checkpoint and declare its convention |

"Lowercase" says whether the UFAL backend lowercases the input for that
language's model.

## Notes

- **Code-switched varieties.** `iden` and `trde` must be chosen explicitly:
  nothing detects code-switching.
- **Japanese, Korean and Thai.** Raw text is **experimental** with every
  backend. Raw Japanese and Thai also need a segmenter extra (`japanese` or
  `japanese-sudachi`, `thai`). Token slots need no segmenter and are supported.
- **Quality.** A profile that works as documented does not mean output of equal
  quality. Quality differs between languages, backends and models, and has not
  been reviewed by hand for each language.
- **Detection.** `lang="auto"` is **experimental** (`auto` extra) and unreliable
  on short, noisy or code-switched text.
- **Not supported:** Russian.

From Python, {py:data}`mlnorm.SUPPORTED_LANGUAGES` lists the codes and
{py:func}`mlnorm.get_profile` returns a profile.
