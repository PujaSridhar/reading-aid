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
- `robotest/` runs the app's screen in a simulated Android 13 phone (Robolectric) on a desktop,
  with the real models: see "Simulated phone test" below.
- `jvm/` the desktop build of `core`, `evalcli`, `appcheck` and `robotest`: `gradle -p android/jvm :evalcli:installDist`.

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

## Simulated phone test (24 Dec)

    MODELS_DIR=<folder with models.json> SIGN_PHOTO=<a sign photo> gradle -p android/jvm :robotest:test

It opens the app in a simulated Android 13 phone and checks that the three buttons show and
carry spoken labels for TalkBack, that Read a sign opens the camera app, and that a saved
photo picked from the gallery is read and its lines handed to the speech engine in Kannada.
Run on 24 Dec with the big Kannada reader on 4 held-out signs (23, 8, 66 and 72): all checks
passed; it spoke "ರಾಮವಸತಿಗೃಹ", "ಬುದ್ದ ಪೂರ್ಣಿಮೆ / ಬಹುಜನ ವಿಮೋಚನಾ / ದಿನಾಚರಣೆ", "ಸಚಿ ರೈಡಲ್ ಹೌಸ್ / ಸ್ವೈಲ್ ಆಪ್ ಬೈಡ್"
and "ಶ್ರೀಜಯ್ ದಂತಾಲಯ", about 3 s per photo including loading the models. Not covered: a real
camera, a real voice, and real phone speed. androidx.test is only on Google's Maven, so the
few classes Robolectric touches are stubbed in `robotest/src/test/java/androidx`.

## Wider checks (26 Dec)

`robotest/.../WiderChecksTest.kt` runs in the same simulated phone (it reads the held-out
list and photos from `data/real_kn`, or HELDOUT_TSV and HELDOUT_IMAGES):

- All 32 held-out signs, one after another in one sitting: no errors, 66.7% of Kannada words
  found (55.8% of what it said was right, 15 signs fully right), about 1.3 s per photo in
  the simulated phone with the big Kannada reader. Same as the desktop runner.
- A photo of a plain wall and a 16 x 12 photo: it says it couldn't find any text.
- A file that isn't a photo: it says sorry, and the buttons work again.
- An 8192-pixel-wide photo: read the same as the 4096-pixel original, about 12 MB extra memory.
- A sideways photo with the camera's turn tag: read the same as upright. Without the tag
  (rare: phone cameras write it) it reads the lines in the wrong order.
- No Kannada voice: it shows the text and says, in English, how to add the voice.
- Camera cancelled, or no camera app: it says so aloud, removes the empty photo, no crash.
- The voice still starting when the reading is done: it speaks once the voice is ready.
- Speech not working at all: the text shows with a note saying why it is silent.
- The Language button goes round all seven languages, and the choice is kept after closing.
- Leaving the app while it reads: no crash.

Fixed on the way (26 Dec): the result text was a TalkBack live region, so with TalkBack on
TalkBack and the app would both read the sign at once (now the app speaks every message
itself, and says "Reading" when it starts); messages such as "No photo was taken" were only
shown, not spoken; a voice that was slow to start, or failed, meant silence with no word why.
Rebuild the app (`cluster/build_app.sh`) to get these fixes into the APK.
