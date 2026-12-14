# Test harness report

Every reader on the same test sets, from `bench/harness.py` (test sets in `bench/testsets.json`).
Times are on one CPU thread. Real photos run the whole pipeline: find the text, cut it into words,
send English words to the English reader, then read the rest.

## Real photos

Words found = share of the true Indian-language words that the reader got exactly right;
right when read = share of what it read that was right. English = English words found on mixed signs.

| Test set | Photos | Reader | Words found | Right when read | English found | ms per photo |
|---|---|---|---|---|---|---|
| real_kn_tuning | 54 | big PARSeq | 66% of 151 | 56% | - | 2336 |
| real_kn_tuning | 54 | EasyOCR | 45% of 151 | 37% | - | 1629 |
| real_kn_heldout | 32 | big PARSeq | 67% of 72 | 56% | - | 2307 |
| real_kn_heldout | 32 | EasyOCR | 35% of 72 | 28% | - | 1514 |
| real_hi_delhi | 3 | big PARSeq | 47% of 15 | 64% | 92% of 12 | 6000 |
| real_hi_delhi | 3 | EasyOCR | 100% of 15 | 83% | 100% of 12 | 4607 |
| mixed_en_kn_iiitg | 48 | big PARSeq | 44% of 48 | 54% | 33% of 49 | 1198 |
| mixed_en_kn_iiitg | 48 | EasyOCR | 29% of 48 | 28% | 16% of 49 | 761 |

- real_kn_tuning: 54 Bengaluru signs; reader settings were tuned on these, so they flatter the readers
- real_kn_heldout: 32 more Bengaluru signs, never used for tuning: the honest Kannada number
- real_hi_delhi: 3 Delhi Metro signs, Hindi and English
- mixed_en_kn_iiitg: 48 real English + Kannada word pairs (TV captions, posters): mixed-language handling

## Synthetic practice images (word crops)

Share of crops read exactly right. Each cell: clean / street / hard.

| Language | big PARSeq | EasyOCR |
|---|---|---|
| Kannada | 94% / 92% / 91% | 94% / 71% / 25% |
| Hindi | 100% / 97% / 90% | 100% / 93% / 63% |
| Marathi | 97% / 98% / 85% | 98% / 95% / 64% |
| Tamil | 98% / 97% / 93% | 81% / 90% / 60% |
| Telugu | 89% / 85% / 80% | 97% / 80% / 33% |
| Malayalam | 89% / 90% / 85% | - / - / - |
| Bengali | 97% / 98% / 91% | 93% / 91% / 50% |

## Reader size and speed

Size of the Indian-language reader alone. Every reader also needs the text finder (10 MB)
and, for English words, the English reader (24 MB, or about 7 MB at int8).

| Reader | Language | Size MB | ms per word |
|---|---|---|---|
| big PARSeq | Kannada | 95.3 | 90.5 |
| big PARSeq | Hindi | 95.4 | 126.4 |
| big PARSeq | Marathi | 95.4 | 145.6 |
| big PARSeq | Tamil | 95.3 | 132.3 |
| big PARSeq | Telugu | 95.3 | 138.5 |
| big PARSeq | Malayalam | 95.4 | 119.7 |
| big PARSeq | Bengali | 95.4 | 100.0 |
| EasyOCR | Kannada | 15.2 | 22.9 |
| EasyOCR | Hindi | 215.4 | 338.0 |
| EasyOCR | Marathi | 215.4 | 304.9 |
| EasyOCR | Tamil | 215.3 | 483.7 |
| EasyOCR | Telugu | 15.2 | 26.0 |
| EasyOCR | Bengali | 215.4 | 301.8 |
