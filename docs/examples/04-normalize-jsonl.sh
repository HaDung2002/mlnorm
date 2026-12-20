# A blank input line stays a blank output line, also with --format jsonl.
printf 'u r late\n\nwanna go?\n' > lines.txt

mlnorm normalize --lang en --backend mfr --backend-config mfr.yaml \
    --input lines.txt --format jsonl
