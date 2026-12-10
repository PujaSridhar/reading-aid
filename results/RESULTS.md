# Week 1 results (10 Dec 2026)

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
