#!/bin/bash -l
# Build the Android app on the login node (no GPU needed), with the small readers inside.
#   bash cluster/build_app.sh          -> /common/users/$USER/reading-aid-work/reading-aid.apk
# The first run downloads Java 17 (unless the node's Java is 17 to 21) and the Android
# SDK command-line tools into $RA_ROOT, and shows the Android SDK licence: read it and type y
# if you agree (the build can't go on without it).
#   LANGS_ARG="kn hi" bash cluster/build_app.sh   only some languages (a smaller app)
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$RA_REPO"
source "$VENV/bin/activate"
SDK="$RA_ROOT/android-sdk"

# 1. Java 17 to 21 (the Android build tools don't run on newer Java, such as the node's Java 25)
if ! java -version 2>&1 | grep -qE 'version "(1[7-9]|2[01])[."]'; then
  if [ ! -x "$RA_ROOT/jdk/bin/java" ]; then
    echo "Getting Java 17 (Eclipse Temurin)..."
    mkdir -p "$RA_ROOT/jdk"
    curl -fsSL "https://api.adoptium.net/v3/binary/latest/17/ga/linux/x64/jdk/hotspot/normal/eclipse" \
      | tar xz -C "$RA_ROOT/jdk" --strip-components=1
  fi
  export JAVA_HOME="$RA_ROOT/jdk"; export PATH="$JAVA_HOME/bin:$PATH"
else
  export JAVA_HOME="$(dirname "$(dirname "$(readlink -f "$(command -v java)")")")"
fi
echo "Java for the build: $("$JAVA_HOME/bin/java" -version 2>&1 | head -1)"

# 2. Android SDK: command-line tools, platform 35, build tools 35
if [ ! -x "$SDK/cmdline-tools/latest/bin/sdkmanager" ]; then
  echo "Getting the Android SDK command-line tools..."
  mkdir -p "$SDK/cmdline-tools"; tmp="$(mktemp -d)"
  curl -fsSL -o "$tmp/tools.zip" https://dl.google.com/android/repository/commandlinetools-linux-11076708_latest.zip
  unzip -q "$tmp/tools.zip" -d "$tmp"
  mv "$tmp/cmdline-tools" "$SDK/cmdline-tools/latest"
  rm -rf "$tmp"
fi
export ANDROID_HOME="$SDK" ANDROID_SDK_ROOT="$SDK"
SM="$SDK/cmdline-tools/latest/bin/sdkmanager"
if [ -z "$(ls "$SDK/licenses" 2>/dev/null)" ]; then
  echo "The Android SDK shows its licence now. Read it, and type y if you agree."
  "$SM" --licenses
fi
[ -d "$SDK/platforms/android-35" ] || "$SM" "platforms;android-35" "build-tools;35.0.0"

# 3. The readers as ONNX files: round 2 if it is there, else round 1
python -c "import onnx" 2>/dev/null || python -m pip install -q onnx
src="$SMALL2_DIR"; [ -f "$src/kannada/student.pt" ] || src="$SMALL_DIR"
echo "Readers from $src"
rm -rf android/app/src/main/assets/models
python export/export_onnx.py --small_dir "$src" --out android/app/src/main/assets/models \
    --langs ${LANGS_ARG:-kn hi mr ta te ml bn}

# 4. The app
cd android
bash ./gradlew --no-daemon -q :app:assembleDebug
cp app/build/outputs/apk/debug/app-debug.apk "$RA_ROOT/reading-aid.apk"
ls -lh "$RA_ROOT/reading-aid.apk"
echo "On your Mac: scp $USER@ilab1.cs.rutgers.edu:$RA_ROOT/reading-aid.apk ~/Downloads/"

# 5. Score the app's own reading code, with the files inside the app, on the 32 unseen Bengaluru signs
bash ./gradlew --no-daemon -q -p jvm :evalcli:installDist
cd "$RA_REPO"
THREADS=4 python bench/eval_kotlin.py --models android/app/src/main/assets/models --lang kn \
    --labels data/real_kn/heldout.tsv --images "data/real_kn/src/Kannada Text Scene Images" \
    --out results/app_kn_heldout.json
