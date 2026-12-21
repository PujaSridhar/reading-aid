# Test harness report, Rutgers iLab, 21 Dec 2026

Copied from `results/harness/REPORT.md` on the cluster after the six small readers
finished training (60,000 steps each, `cluster/submit_all.sh`, commit 188268a).
Times are on one CPU thread of a cluster node.

## Real photos

| Test set | Photos | Reader | Words found | Right when read | English found | ms per photo |
|---|---|---|---|---|---|---|
| real_kn_tuning | 54 | big PARSeq | 66% of 151 | 56% | - | 1855 |
| real_kn_tuning | 54 | small PARSeq | 56% of 151 | 47% | - | 1618 |
| real_kn_tuning | 54 | small PARSeq int8 | 55% of 151 | 46% | - | 1470 |
| real_kn_tuning | 54 | EasyOCR | 45% of 151 | 37% | - | 1435 |
| real_kn_heldout | 32 | big PARSeq | 67% of 72 | 56% | - | 1690 |
| real_kn_heldout | 32 | small PARSeq | 60% of 72 | 51% | - | 1562 |
| real_kn_heldout | 32 | small PARSeq int8 | 60% of 72 | 51% | - | 1311 |
| real_kn_heldout | 32 | EasyOCR | 35% of 72 | 28% | - | 1305 |
| real_hi_delhi | 3 | big PARSeq | 47% of 15 | 64% | 92% of 12 | 3318 |
| real_hi_delhi | 3 | small PARSeq | 47% of 15 | 70% | 100% of 12 | 2727 |
| real_hi_delhi | 3 | small PARSeq int8 | 47% of 15 | 70% | 100% of 12 | 2642 |
| real_hi_delhi | 3 | EasyOCR | 100% of 15 | 83% | 100% of 12 | 5178 |
| mixed_en_kn_iiitg | 48 | big PARSeq | 44% of 48 | 55% | 33% of 49 | 1066 |
| mixed_en_kn_iiitg | 48 | small PARSeq | 31% of 48 | 28% | 33% of 49 | 994 |
| mixed_en_kn_iiitg | 48 | small PARSeq int8 | 29% of 48 | 26% | 33% of 49 | 823 |
| mixed_en_kn_iiitg | 48 | EasyOCR | 29% of 48 | 28% | 16% of 49 | 955 |

## Synthetic practice images (word crops): clean / street / hard

| Language | big PARSeq | small PARSeq | small PARSeq int8 | EasyOCR |
|---|---|---|---|---|
| Kannada | 93% / 93% / 87% | 98% / 96% / 93% | 98% / 96% / 91% | 94% / 72% / 27% |
| Hindi | 97% / 95% / 93% | 98% / 97% / 94% | 98% / 97% / 94% | 100% / 95% / 62% |
| Marathi | 95% / 97% / 94% | 99% / 99% / 98% | 99% / 99% / 97% | 99% / 97% / 65% |
| Tamil | 98% / 97% / 94% | 100% / 100% / 98% | 100% / 100% / 98% | 79% / 85% / 52% |
| Telugu | 85% / 85% / 75% | 88% / 89% / 83% | 88% / 88% / 83% | 97% / 80% / 36% |
| Malayalam | 91% / 94% / 79% | 96% / 97% / 91% | 96% / 97% / 90% | - / - / - |
| Bengali | 99% / 96% / 94% | 99% / 98% / 95% | 99% / 98% / 94% | 95% / 86% / 45% |

## Reader size and speed (Indian-language reader alone)

| Reader | Size MB | ms per word |
|---|---|---|
| big PARSeq | 95.3-95.4 | 85-92 |
| small PARSeq | 24.0-24.1 | 29-34 |
| small PARSeq int8 | 7.3-7.4 | 24-28 |
| EasyOCR Kannada, Telugu | 15.2 | 27-29 |
| EasyOCR Hindi, Marathi, Tamil, Bengali | 215.3-215.4 | 379-508 |

## What it says

- The int8 small reader is 13 times smaller and about 3.5 times faster per word than the
  big one, and int8 costs almost nothing against the fp32 small reader.
- On synthetic images the small readers beat the big ones in every language. On real
  photos they do not: Kannada held-out 60% against 67%, tuning photos 55% against 66%,
  and the small, low-resolution TV-caption words of the IIITG pairs 29% against 44%.
  The small readers learned the synthetic images too well; the gap is real photos.
- Hindi on 3 Delhi signs: the same Hindi words, and all 12 English words.
