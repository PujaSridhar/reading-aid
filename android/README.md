# Android app

One screen, made for TalkBack: a big **Read a sign** button opens the phone's camera; the
photo is read on the phone (no internet permission at all) and spoken, each word in its
own language's voice (Android's text-to-speech, using the phone's offline voices).
**Language** cycles through the seven languages; **Read a saved photo** reads a picture
from the gallery. Android 10 or later.

- `core/` the reading steps in plain Kotlin, shared by the app and the desktop runner:
  text finder (PP-OCRv6 ONNX with rapidocr's settings), box ordering, cropping, word
  cutting, the readers (ONNX, 8-bit), the English check, clean-up. Every step copies
  `pipeline/read_aloud.py`, down to the resize filters.
- `app/` the Android screen, camera, photo loading and speech.
- `evalcli/` desktop runner of `core/` for `bench/eval_kotlin.py`, which scores it on the
  test photos with the same scoring as the harness.
- `appcheck/` compiles the app's Kotlin against the Android framework classes from Maven
  Central, to catch mistakes without the Android SDK.
- `jvm/` the desktop build of `core`, `evalcli` and `appcheck`: `gradle -p android/jvm :evalcli:installDist`.

Models go in `app/src/main/assets/models` (`export/export_onnx.py` writes them; not committed).

## Build

On the Rutgers cluster: `bash cluster/build_app.sh` (see `cluster/RUN.md`). Elsewhere, with
the Android SDK: export the models, then `./gradlew :app:assembleDebug`.

## Checked so far (22 Dec)

The Kotlin reading code, run on a desktop with the big Kannada reader exported to 8-bit
ONNX, reads the real photos as the Python pipeline does: 68% of Kannada words on the 32
held-out signs (Python 67%), 68% on the 54 tuning signs (Python 66%), 48% of the Kannada
and 33% of the English words on the mixed pairs (Python 44% and 33%). 8-bit ONNX reads
the 150 hard synthetic Kannada crops exactly as well as full size (97 each).
Built on the Rutgers cluster on 22 Dec (`cluster/build_app.sh`): a 110 MB app with all seven
round 2 readers inside. Its own reading code, with those 8-bit files, finds 64% of Kannada
words on the 32 held-out signs (round 2 in PyTorch 64%, big reader 67%), at about 0.7 s per
photo on 4 cluster CPU threads. Not yet run on a phone.
