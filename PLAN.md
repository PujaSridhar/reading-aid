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

## English on two-language signs (done 13 Dec)
- [x] Every word read by the Indian-language PARSeq and an English PARSeq-tiny (24 MB);
      the more confident one wins. English spoken with the English voice.
- [x] Delhi signs: 11 of 12 English words right (was 0). Kannada-only photos unchanged (67%).
- [ ] English and Indian text glued with no gap is still read as one word (IIITG pairs:
      33% of English found). Split a box where the reader's script changes, or cut at
      strong colour edges.
- [ ] More real two-language photos, ideally your own (bus boards in Kannada + English).

## Next: fix what the real photos showed
- Word gaps: better word splitting for Devanagari (headline hides gaps) and tight shop
  fonts; or train the reader on whole lines.
- Duplicated words from split boxes.

## Small reader per language (job written 14 Dec, runs on the Rutgers cluster)
- [x] `train/distill.py`: PARSeq-tiny (6M parameters, 24 MB, 7.4 MB int8) taught by the
      big PARSeq: its own answers plus the big reader's word-by-word odds. Starts from the
      English PARSeq-tiny weights. Trains on synthetic words drawn on the fly (Wikipedia
      word lists, sign fonts, glare, blur, foil); Kannada also on crops from 700 unlabelled
      Bengaluru photos, labelled by the big reader where it is sure. Test words are kept out.
- [x] Slurm job, setup script and steps to run: `cluster/RUN.md`. Checked here on a short
      CPU run: after 400 small steps on made-up syllables only, it reads 25% of the clean
      Kannada test words (big reader 72%). The real numbers come from the cluster.
- [x] Ran the six jobs on iLab (20-21 Dec), scored with the harness
      (`results/harness/REPORT_cluster_2026-12-21.md`). int8 small reader: 7.4 MB, about
      26 ms per word (big: 95 MB, about 90 ms). Synthetic: better than the big reader in all
      seven languages. Real Kannada held-out: 60% of words (big 67%); IIITG low-resolution
      pairs: 29% (big 44%). Short of the target on real photos.
- [x] Round 2 (run 21-22 Dec, `cluster/submit_round2.sh`): start from round 1, 20,000 steps
      on words drawn onto real street photos, more blur and low resolution, Kannada real crops
      at 35% (was 15%). Kannada held-out 64% (round 1 60%, big 67%); tiny TV-caption words did
      not improve (27%, big 44%). `results/harness/REPORT_cluster_2026-12-22_round2.md`.
- [ ] Score round 2 at int8 (`READERS=small2_int8 sbatch --export=ALL cluster/harness.sbatch`).
- [ ] A bigger real test set (her own photos): 72 held-out words can't separate 64% from 67%.
- [ ] If round 2 still falls short: a bigger student (embed 256, about 13 MB int8), or real
      crops for more languages (Bharat Scene Text, IndicSTR12).
- [ ] Export the small readers to ONNX int8 for the phone.

## Test harness (built 14 Dec)
- [x] `bench/harness.py`: every reader on the same test sets, real photos apart from
      synthetic, English on mixed signs, size and time per word. One report in
      `results/harness/REPORT.md`. New test sets are one entry in `bench/testsets.json`
      (`bench/HARNESS.md`).
- [ ] Test sets to add: medicine strips (name and expiry), currency notes, her own photos,
      an aiming test (needs its own scorer).

## Android app (started 22 Dec)
- [x] Readers exported to ONNX, 8-bit (`export/export_onnx.py`): about 10 MB each; 8-bit
      reads as well as full size.
- [x] Reading steps in plain Kotlin (`android/core`), scored on a desktop on the same
      photos as the Python pipeline: the same accuracy (68% vs 67% on unseen Kannada signs).
- [x] App: one big button, the phone's camera, offline speech per word language, TalkBack
      labels, language switch, read a saved photo (`android/app`). Builds on the cluster:
      `cluster/build_app.sh`, which also scores the app's own reading code with round 2 inside.
      Built 22 Dec: 110 MB; the app's reading finds 64% of words on unseen Kannada signs.
- [ ] Run it on a phone: time from tap to first word on a budget phone (target under 2 s),
      offline voices for each language.
- [ ] Aiming help (spoken cues before the photo), a camera view inside the app.

## Users
- 5 blind users through an NGO; words read right and time per read. Native speakers to
  listen to the eSpeak voices for each language.
