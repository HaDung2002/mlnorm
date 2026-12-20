printf 'u\tyou\nr\tare\nlate\tlate\n\nwanna\twant to\ngo\tgo\n\n' > gold.norm
printf 'u\tyou\nr\tr\nlate\tlate\n\nwanna\twant to\ngo\tgo\n\n' > pred_a.norm
printf 'u\tyou\nr\tare\nlate\tlate\n\nwanna\twanna\ngo\tgo\n\n' > pred_b.norm

mlnorm evaluate --gold gold.norm --pred pred_a.norm
mlnorm evaluate --gold gold.norm --pred pred_a.norm --json
mlnorm compare --gold gold.norm --pred baseline:pred_a.norm candidate:pred_b.norm
