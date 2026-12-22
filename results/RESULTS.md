# Results

Updated 13 Dec 2026. Week 1 results (10 Dec) are kept at the bottom.

**What is real and what is synthetic.** Section 1 is real photos of real signs.
Section 2 is synthetic: text I rendered with fonts and then damaged on purpose.
Synthetic scores are useful for comparing readers and languages, but they are always
higher than what a phone will get on the street. All labels for the real photos were
typed by me from looking at each photo, so a few may be wrong.

**14 Dec:** every reader on every test set now comes from one harness
(`bench/harness.py`). Its report is [harness/REPORT.md](harness/REPORT.md); the numbers
there match the sections below. The small readers trained on the Rutgers cluster will be
added to the same report (`cluster/RUN.md`).

**21 Dec: small readers.** The int8 small readers trained on the Rutgers cluster are
7.4 MB each (big: 95 MB) and about 3.5 times faster per word. They beat the big readers on
synthetic images in all seven languages but not on real photos: 60% of Kannada words on
the 32 held-out Bengaluru signs (big 67%). Full table:
[harness/REPORT_cluster_2026-12-21.md](harness/REPORT_cluster_2026-12-21.md).

**22 Dec: round 2.** A second, shorter training round on words drawn onto real street
photos brought the small Kannada reader to 64% of words on the held-out signs (round 1:
60%, big: 67%). [harness/REPORT_cluster_2026-12-22_round2.md](harness/REPORT_cluster_2026-12-22_round2.md).

## 0. English words on two-language signs (added 13 Dec, evening)

Most Indian signs carry English next to the Indian-language text. Until now every word
went to the Indian-language reader, so the English half came out as nonsense in the
wrong script (and the speech read it out). Now every word is also read by a small
English reader, [PARSeq-tiny](https://github.com/baudm/parseq) (Apache-2.0, 6M
parameters, 24 MB), and the word goes to whichever reader is more sure of it. English
words are spoken with eSpeak's English voice, in the same audio file.

| Test (real photos) | English words found | Indian words found | Indian words output that are right | Char. error, Indian text |
|---|---|---|---|---|
| Delhi Metro, 3 signs, 12 English + 15 Hindi words, **before** | 0% | 47% | 33% | 124% |
| Delhi Metro, **after** | **92%** (11/12) | 47% | 64% | 25% |
| English+Kannada word pairs, 48 pairs, **before** | 0% | 44% | 42% | 58% |
| English+Kannada word pairs, **after** | **33%** (16/49) | 44% | 54% | 44% |
| Kannada held-out 32 photos, **before** | - | 67% | 55% | 34% |
| Kannada held-out 32 photos, **after** | - | **67%** (no change) | 56% | 33% |

(PARSeq reader. "Before" is the same code with `--no_english`.)

What this shows:

- **When an English word sits apart from the Indian-language text, it is read right
  almost every time**: on the word pairs, all 16 English words that were cut out on
  their own were read and sent to English correctly. On the Delhi signs the one miss
  is "(ISBT)" in brackets.
- **The 33% on the word pairs is a cutting problem, not a reading problem.** Those
  images (from the [IIITG-MLRIT2022](https://github.com/Naosekpam/IIITG-MLRIT2022-Scene-Text)
  test set, mostly TV news captions) glue the English and Kannada crops edge to edge,
  so the gap splitter sees one word and both readers fail. Real signs usually put the
  two languages on separate lines, as the Delhi signs do.
- **Kannada-only signs are not hurt**: same 67% of words found, slightly fewer wrong
  words, because junk English-looking marks now go to the English reader and are dropped.
- Cost: about 0.1-0.2 s more per photo on one CPU thread (the English reader is
  4x smaller than the Kannada one), and 24 MB more on disk.
- EasyOCR's Hindi model already includes English letters, so it reads both halves of
  the Delhi signs (100%). Its Kannada model does much worse on the word pairs (16%
  English, 29% Kannada), so PARSeq + the English reader stays the main path.

Tried first and dropped: a tiny script classifier (0.2 MB CNN) trained on 21,000
rendered words in the 7 scripts and English. It was 98% right on held-out rendered
words but called many real English words "Indian" (PROFIT, KELLY, justify at 99%),
so it was not used. Comparing the two readers' own confidence worked far better and
needs no extra model.

Caveats: the real English test is small (12 words on 3 Delhi signs, 49 words in
TV-style crops), and I typed all the labels myself from the images.

## 1. Real photos, end to end (photo -> words)

### Kannada: 86 photos of Bengaluru shop, road and office signs

Source: [Anoshor/KannadaSceneTextDataset](https://github.com/Anoshor/KannadaSceneTextDataset)
(804 photos, no labels). I labelled the main legible text on 86 of them and split
them before tuning:

- 54 photos (151 words) were used to choose the pipeline settings.
- 32 photos (72 words) were held back and run **once**, after the settings were fixed.
  This is the honest number.

| Reader | Words found (held-out 32) | Signs fully right (held-out) | Words found (54 tuning) | Signs fully right (tuning) |
|---|---|---|---|---|
| IndicPhotoOCR PARSeq Kannada | **67%** | **47%** | 66% | 50% |
| EasyOCR Kannada | 35% | 22% | 45% | 22% |
| Tesseract `kan` fast | 18% | 13% | 21% | 6% |

"Words found" = share of labelled words that appear exactly in the output.
About 55% of the words PARSeq outputs are right; the rest are small print I did not
label, duplicates and misreads. Time per photo was about 2.4 s on one shared cloud CPU
thread (detection is most of it).

What goes wrong on real photos, in order of how often:
1. Words run together when the gap between them is small (ರಾಮವಸತಿಗೃಹ for ರಾಮ ವಸತಿ ಗೃಹ).
   The words are right; the spaces are missing.
2. The text finder splits one word into two boxes, so part of it is read twice
   (ಡ್ಯೂರೆ ರೋಫ್ಲೆಕ್ಸ್).
3. Conjuncts and stylised shop fonts (ಬ್ರೈಡಲ್ -> ರೈಡಲ್, ತಾಂತ್ರಿಕ misread).
4. Signs that fill the whole frame: the text finder misses them. Fixed by trying again
   with a border added when nothing is found.

Fixes made this week from these photos: the ರ್ "arkavattu" mark was being read as
the digit ೯ (now fixed in clean-up, e.g. ಪಾಕಿ೯೦ಗ್ -> ಪಾರ್ಕಿಂಗ್), and the fallback border.
Settings tried on the 54 tuning photos are in the table at the end.

### Hindi: 3 photos of Delhi Metro signs (15 words)

From the IndicPhotoOCR repository's test images. Far too few to rank anything; it is a
smoke test that the pipeline works outside Kannada.

| Reader | Words found | Signs fully right |
|---|---|---|
| EasyOCR Devanagari | 100% | 3/3 |
| Tesseract `hin` fast | 87% | 2/3 |
| PARSeq (Marathi checkpoint) | 47% | 2/3 |

PARSeq reads the Hindi words right but runs them together (मेट्रोस्टेशन), because
the headline over Devanagari text hides the gaps between words. EasyOCR also reads
the English half of the sign (it loads Hindi + English), while the Indian-language-only
readers turn English into nonsense. Most real signs in India are bilingual, so this
matters a lot (see "Next").

No real photos were found for Marathi, Tamil, Telugu, Malayalam or Bengali that I could
reach from my workspace.

## 2. Synthetic word crops, all 7 languages

Per language: 140-225 sign, bus and medicine phrases (written by me) plus words from
Google's language sample texts, in 5-8 fonts each.

- **clean**: plain render
- **street**: tilt, perspective, uneven light, blur, low resolution, noise, heavy JPEG
- **hard**: one of: a glare spot, very low light (15-30% brightness plus noise), or grey
  text on a shiny silver background like a medicine strip

Word accuracy = whole crop read exactly right (spaces ignored). Size is the weights
file. ms = median per crop, 1 CPU thread on a shared cloud server.

| Language | Reader | Size MB | Clean | Street | Hard | Hard, one-word crops | ms/crop |
|---|---|---|---|---|---|---|---|
| Kannada (225) | parseq | 95 | 94% | 92% | 91% | 94% | 95 |
| Kannada (225) | easyocr | 15 | 94% | 71% | 25% | 26% | 24 |
| Kannada (225) | tesseract | 4 | 95% | 70% | 11% | 12% | 6 |
| Hindi (200) | parseq | 95 | 100% | 97% | 90% | 91% | 78 |
| Hindi (200) | easyocr | 215 | 100% | 93% | 63% | 64% | 290 |
| Hindi (200) | tesseract | 1 | 96% | 70% | 16% | 17% | 6 |
| Hindi (200) | parseq_hindi_ckpt | 95 | 81% | 81% | 75% | 82% | 94 |
| Marathi (198) | parseq | 95 | 97% | 98% | 85% | 87% | 108 |
| Marathi (198) | easyocr | 215 | 98% | 95% | 64% | 65% | 358 |
| Marathi (198) | tesseract | 2 | 89% | 65% | 10% | 10% | 8 |
| Tamil (182) | parseq | 95 | 98% | 97% | 93% | 95% | 136 |
| Tamil (182) | easyocr | 215 | 81% | 90% | 60% | 60% | 439 |
| Tamil (182) | tesseract | 3 | 91% | 54% | 9% | 10% | 5 |
| Telugu (169) | parseq | 95 | 89% | 85% | 80% | 81% | 137 |
| Telugu (169) | easyocr | 15 | 97% | 80% | 33% | 31% | 34 |
| Telugu (169) | tesseract | 3 | 94% | 49% | 6% | 6% | 10 |
| Malayalam (140) | parseq | 95 | 89% | 90% | 85% | 88% | 132 |
| Malayalam (140) | tesseract | 5 | 70% | 40% | 6% | 6% | 7 |
| Bengali (197) | parseq | 95 | 97% | 98% | 91% | 93% | 140 |
| Bengali (197) | easyocr | 215 | 93% | 91% | 50% | 51% | 317 |
| Bengali (197) | tesseract | 1 | 80% | 59% | 10% | 11% | 5 |

`parseq_hindi_ckpt` is IIT Jodhpur's own Hindi checkpoint. Their Marathi checkpoint
reads the same script and did much better on Hindi, so the pipeline now uses the
Marathi checkpoint for Hindi.

### Which languages work well (synthetic, best reader = PARSeq)

| Language | Verdict | Hard test |
|---|---|---|
| Tamil | Works well | 93% |
| Kannada | Works well; real photos tested (67% of words) | 91% |
| Bengali | Works well | 91% |
| Hindi | Works well with the Marathi checkpoint | 90% |
| Marathi | Good; glare and dark crops hurt it more | 85% |
| Malayalam | Good, but no second reader to compare (EasyOCR has no Malayalam) | 85% |
| Telugu | Weakest; mistakes even on clean text (89%) | 80% |

- PARSeq is the only reader that holds up on the hard test in every language.
  Tesseract collapses (6-17%) and EasyOCR falls to 25-64%.
- Size: every PARSeq checkpoint is 95 MB of fp32 weights (Kannada shrank to 28 MB as
  int8 for about 1 point of accuracy in week 1; the others should behave the same but are not yet
  checked). EasyOCR's Kannada and Telugu models are 15 MB, but its Devanagari, Tamil and
  Bengali models are an older, 215 MB design and 3-4x slower, so not phone-sized.
- PARSeq reads one word at a time; multi-word crops get their spaces dropped. That is
  why the pipeline cuts lines into words first, and why gaps are its main weakness.

### Speech

eSpeak NG has offline voices for all 7 languages and produced audio for each test
phrase. Phonemes look right on spot checks (one small slip: Bengali বাস came out as
"baʃ"). Nobody has listened to them yet; a native speaker should.

## Pipeline settings tried (Kannada, 54 tuning photos, PARSeq)

| Box margin (unclip) | Border | Join overlapping boxes | Words found | Output right | CER | Signs fully right |
|---|---|---|---|---|---|---|
| 1.6 | always | yes | 54% | 55% | 0.31 | 48% |
| 2.0 | always | yes | 51% | - | 0.34 | 46% |
| 2.0 | only if nothing found | no | 66% | 55% | 0.34 | 50% |
| 2.0 | only if nothing found | yes (25% overlap) | 58% | - | 0.32 | 48% |
| 1.8 | only if nothing found | yes (25% overlap) | 62% | 60% | 0.29 | 54% |
| 2.0 | only if nothing found | yes (50% overlap) | 63% | 58% | 0.34 | 52% |
| **1.8** | **only if nothing found** | **no** (chosen) | **66%** | 56% | **0.30** | 50% |

Joining overlapping boxes removes some repeated words but also joins neighbouring
words, so it is off by default (`--merge` turns it on).

---

# Week 1 results (10 Dec 2026, synthetic only)

## Word reading on SYNTHETIC Kannada crops

400 rendered words/phrases (74 sign and medicine phrases I wrote + 126 words from
EasyOCR's Kannada word list), 5 Kannada fonts. "street" adds tilt, perspective,
uneven light, blur, low resolution, noise and heavy JPEG. Scored after the same
clean-up for every model. Speed = median per word, 1 CPU thread on a cloud server
(a budget phone core will be slower, likely 2-4x).

| Reader | Size | Clean word acc | Street word acc | Street CER | ms/word |
|---|---|---|---|---|---|
| Tesseract 5 `kan` fast | 3.6 MB | 92.5% | 64.0% | 18.6% | 8 |
| EasyOCR `kannada_g2` (CRNN) | 15 MB (3.9 MB int8 ONNX) | 91.5% | 70.5% | 4.4% | 30 |
| IndicPhotoOCR PARSeq Kannada (IIT Jodhpur) | 95 MB fp32, 28 MB int8 | 90.5% | **91.5%** | 3.9% | 115 (82 int8) |
| PARSeq int8 (dynamic, PyTorch) | 28 MB | - | 90.5% | 4.0% | 82 |

Caveats:
- Synthetic text is rendered with clean fonts. Tesseract is trained on rendered fonts
  too, so its clean score is flattering. Real boards and curved strips will be harder.
- PARSeq reads single words (max 25 characters) and drops spaces, so the pipeline
  cuts each line into words first.
- EasyOCR's word accuracy is lower than its CER suggests: most misses are one sign.

## End to end on 4 synthetic boards (bus board, stand name, medicine label, shop)

| Reader | Words right | Read time per photo |
|---|---|---|
| EasyOCR | 12 / 13 (missed the "ಡಿ" in 500ಡಿ) | 70-115 ms |
| PARSeq | 11 / 13 (ಮೆಜೆಸ್ಟಿಕ್ -> ಮಜೆಸ್ಟಿಕ್, ತೆರೆದಿದೆ -> ತೆರೆದಿದ) | 220-570 ms |

Finding text (PP-OCRv6 det_small) takes 400-700 ms on a 1200x900 photo, 1 thread.
Speech (eSpeak NG Kannada) takes under 40 ms. Its phonemes look right
(ನಿಲ್ದಾಣ -> nildaːɳɐ, 500 -> ಐನೂರು), but nobody has listened to it yet.

## Fixes found along the way
- Readers confuse ಂ (anusvara) with ೦ (Kannada zero): same shape. A speech engine
  would say "zero", so clean-up turns ೦ after a letter into ಂ.
- The detector sometimes boxes a subscript letter (ottakshara) separately, which
  repeated a letter. Bigger box margins + dropping small boxes inside a line fixed it.

## Not tested yet
- Any real photo (Bharat Scene Text Kannada test set, or photos from Bengaluru)
- PaddleOCR's Kannada reader `ka_PP-OCRv4_rec_mobile` (about 8 MB, built for phones):
  its download host is blocked from my workspace
- Neural Kannada voices (MMS-TTS kan, Indic Parler-TTS): hosts blocked; MMS is non-commercial
- Anything on an actual Android phone
