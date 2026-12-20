mkdir -p corpus
printf 'u r late\nwanna go?\n' > corpus/posts.txt
printf 'id,text\n1,u r late\n2,wanna go?\n' > corpus/posts.csv

mlnorm normalize-dataset --lang en --backend mfr --backend-config mfr.yaml \
    --input-dir corpus --output-dir corpus-norm --file-format text
mlnorm normalize-dataset --lang en --backend mfr --backend-config mfr.yaml \
    --input-dir corpus --output-dir corpus-norm --file-format csv

cat corpus-norm/posts.txt
# The CSV output starts with a UTF-8 byte order mark; the text output does not.
python -c 'import sys; [print(p, open(p, "rb").read(3) == b"\xef\xbb\xbf") for p in sys.argv[1:]]' \
    corpus-norm/posts.txt corpus-norm/posts.csv
