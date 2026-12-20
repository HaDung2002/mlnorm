# The command line reads backend settings from a YAML file.
printf 'normdict_dir: dicts\n' > mfr.yaml
printf 'u r late\nwanna go?\n' > posts.txt

mlnorm normalize --lang en --backend mfr --backend-config mfr.yaml --input posts.txt
