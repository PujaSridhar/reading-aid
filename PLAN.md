# Plan

## Week 1 (done 10 Dec, except real photos)
- [x] Project, scoring, synthetic Kannada test set
- [x] Baselines: Tesseract, EasyOCR, IndicPhotoOCR PARSeq (size, speed, accuracy)
- [x] End-to-end photo -> speech pipeline, offline
- [x] EasyOCR Kannada exported to ONNX (fp32 checked; int8 not scored)
- [ ] Score on real Kannada photos: Bharat Scene Text Kannada test split (720 words) + your own photos
- [ ] Add PaddleOCR ka_PP-OCRv4_rec_mobile to the benchmark

## Week 2: a small, accurate reader
- Fine-tune on the Rutgers cluster: PARSeq-tiny or a CRNN/SVTR-tiny on Bharat Scene Text
  Kannada + IndicSTR12 + synthetic boards, distilled from the PARSeq Kannada model.
  Target: PARSeq-level street accuracy at under 10 MB and under 50 ms per word.
- Score int8 ONNX on real crops.
- Add English (most Bengaluru boards are Kannada + English) and route numbers.

## Week 3: Android app
- One big button, works with TalkBack, no internet.
- ONNX Runtime Mobile for the detector and reader; Android TextToSpeech with the
  phone's own offline Kannada voice, eSpeak NG as fallback.
- Test on a budget phone (2-3 GB RAM). Target under 2 s from tap to first word.

## Week 4: users
- 5 blind users through an NGO; words read right and time per read.
