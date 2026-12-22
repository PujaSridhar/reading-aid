# Round 2 small readers, Rutgers iLab, 22 Dec 2026

Round 2 (`cluster/submit_round2.sh`, commit 5c4f7b3) started from each round 1 small reader
and trained 20,000 more steps (1.5 to 2 hours a language) on words drawn onto real street
photos, with more blur and low resolution, and more real Kannada crops. Only the fp32
round 2 readers were scored: the int8 run was dropped by a quoting slip in the script
(fixed after). Round 1 int8 scored the same as round 1 fp32 on real photos.

## Real photos (Indian-language words found / right when read / English found)

| Test set | big PARSeq (95 MB) | round 1 small int8 (7.4 MB) | round 2 small (fp32) |
|---|---|---|---|
| real_kn_heldout, 32 signs, 72 words | 67% / 56% / - | 60% / 51% / - | 64% / 55% / - |
| real_kn_tuning, 54 signs, 151 words | 66% / 56% / - | 55% / 46% / - | 60% / 50% / - |
| real_hi_delhi, 3 signs | 47% / 64% / 92% | 47% / 70% / 100% | 47% / 70% / 100% |
| mixed_en_kn_iiitg, 48 pairs | 44% / 55% / 33% | 29% / 26% / 33% | 27% / 26% / 33% |

## Synthetic practice images, clean / street / hard (round 2)

Kannada 98/96/93, Hindi 98/98/95, Marathi 99/100/98, Tamil 100/100/99, Telugu 88/90/82,
Malayalam 96/96/91, Bengali 99/99/95. About the same as round 1.

## Training summaries (synthetic test crops, small vs big)

kn 0.854 vs 0.717 (real crop agreement 1.0 on 222 crops), mr 0.910 vs 0.901, ta 0.910 vs 0.912,
te 0.789 vs 0.617, ml 0.824 vs 0.760, bn 0.906 vs 0.897. Size 24.1-24.2 MB fp32, 7.3-7.4 MB int8.

## What it says

- Round 2 closed about half the real-photo gap on Kannada: 64% of words on the held-out
  signs (round 1: 60%, big: 67%), 60% on the tuning signs (round 1: 55%, big: 66%).
- With 72 held-out words, 64% against 67% is two words, so the held-out set is now too
  small to tell these readers apart. A bigger real test set is needed.
- Tiny, low-resolution TV-caption words (IIITG pairs) did not improve: 27% against 44%.
- The check on held-out real crops (agreement with the big reader where it is sure)
  hit 100%: those crops are too easy to choose between saves.
