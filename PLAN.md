# Plan

## Week 1 (done 10 Dec)
- [x] Project, scoring, synthetic Kannada test set
- [x] Baselines: Tesseract, EasyOCR, IndicPhotoOCR PARSeq (size, speed, accuracy)
- [x] End-to-end photo -> speech pipeline, offline
- [x] EasyOCR Kannada exported to ONNX (fp32 checked; int8 not scored)

## Testing and more languages (done 13 Dec)
- [x] Real Kannada photos: 86 Bengaluru signs labelled, 32 held out. PARSeq finds 67% of words
- [x] Harder synthetic test: glare, low light, medicine-strip foil
- [x] Hindi, Marathi, Tamil, Telugu, Malayalam, Bengali: reading, speech, benchmarks
- [x] Hindi switched to the Marathi PARSeq checkpoint (90% vs 75% on the hard test)
- [ ] Real photos for the six new languages, and your own Bengaluru photos (bus boards,
      medicine strips), which the public set lacks
- [ ] Bharat Scene Text (IIT Jodhpur) real test splits, 720 Kannada words: download was not
      reachable from my workspace; try from the Rutgers cluster
- [ ] PaddleOCR mobile recognisers (ka/ta/te/devanagari, about 8 MB): host blocked from my workspace

## Next: fix what the real photos showed
- English and Indian-language text on one sign: add a script check per word box
  (IndicPhotoOCR ships a script identifier) and send English boxes to an English reader.
  Without this, the English half of most signs comes out as nonsense.
- Word gaps: better word splitting for Devanagari (headline hides gaps) and tight shop
  fonts; or train the reader on whole lines.
- Duplicated words from split boxes.

## Then: a small reader per language
- Fine-tune on the Rutgers cluster: PARSeq-tiny or SVTR-tiny distilled from the PARSeq
  checkpoints, on Bharat Scene Text + IndicSTR12 + synthetic boards. Target: PARSeq-level
  accuracy at under 10 MB and under 50 ms per word. Telugu needs the most work.
- int8 ONNX for every language, scored on real crops.

## Android app
- One big button, works with TalkBack, no internet. Language picked once in settings.
- ONNX Runtime Mobile for the detector and reader; Android TextToSpeech with the
  phone's own offline voice, eSpeak NG as fallback.
- Test on a budget phone (2-3 GB RAM). Target under 2 s from tap to first word.

## Users
- 5 blind users through an NGO; words read right and time per read. Native speakers to
  listen to the eSpeak voices for each language.
