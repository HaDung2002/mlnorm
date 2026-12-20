from mlnorm import Normalizer, normalize_dataset

nz = Normalizer(lang="en", backend="mfr",
                backend_config={"normdict_dir": "dicts"})

# corpus/ was created by 08-normalize-dataset.sh
n = normalize_dataset(nz, "corpus", "corpus-api", "csv", text_field="text")
print(n, "records")
print(open("corpus-api/posts.csv", encoding="utf-8-sig").read(), end="")
