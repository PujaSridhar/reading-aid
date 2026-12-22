# Training the small readers on the Rutgers iLab cluster

The big PARSeq readers are about 95 MB each. `train/distill.py` trains a reader a quarter
the size (6M parameters, 24 MB, about 7 MB at int8) to copy the big reader's answers on
millions of synthetic words (Wikipedia word lists drawn in sign fonts, with glare, blur and
foil) plus, for Kannada, word crops cut from 700 unlabelled Bengaluru photos. Hindi and
Marathi share one reader, so there are six jobs. Each takes about 3 hours on one GPU.

Everything big (Python environment, word lists, checkpoints) goes in
`/common/users/$USER/reading-aid-work`. The trained readers stay on the cluster in
`/common/users/$USER/reading-aid-work/small/<language>/`.

## 1. Set up (once, on the login node, 20-30 minutes)

```bash
ssh <netid>@ilab1.cs.rutgers.edu
tmux new -s ra                      # so a dropped connection doesn't stop setup
cd /common/users/$USER
git clone https://github.com/PujaSridhar/reading-aid
cd reading-aid
bash cluster/setup.sh
bash cluster/setup.sh check
```

**Paste back:** the output of `bash cluster/setup.sh check`.

## 2. Short trial run (optional, about 10 minutes)

Checks that the GPU works and how fast training goes, before six 3-hour jobs.

```bash
sbatch -G 1 --export=ALL,LANG_CODE=kn,STEPS=2000,SMALL_DIR=/common/users/$USER/reading-aid-work/trial cluster/distill.sbatch
squeue -u $USER                      # wait until the job is gone
tail -n 8 slurm-logs/ra-distill-*.out
```

**Paste back:** those last lines (they include `img_per_s`, `test_acc` and a `SUMMARY` line).

## 3. Train all six readers

```bash
bash cluster/submit_all.sh           # or: bash cluster/submit_all.sh -G a4500:1  to pick a GPU type
squeue -u $USER
```

If a job stops early (node taken back, time limit), submit the same language again and it
carries on from its last save:
`sbatch -G 1 --export=ALL,LANG_CODE=ta cluster/distill.sbatch`

**Paste back** when `squeue -u $USER` shows nothing left:

```bash
grep -h SUMMARY slurm-logs/ra-distill-*.out
```

## 4. Score every reader (CPU, about 2 hours)

```bash
sbatch cluster/harness.sbatch
squeue -u $USER                      # wait until it is gone
cat results/harness/REPORT.md
```

**Paste back:** `REPORT.md`. It has the big and small readers side by side on real
Bengaluru and Delhi photos, the English + Kannada pairs, the synthetic test images for all
seven languages, and each reader's size and time per word.

## Settings

`cluster/distill.sbatch` takes these through `--export=ALL,...`:
`LANG_CODE` (kn mr ta te ml bn; Hindi uses the Marathi reader), `STEPS` (default 60000),
`WORKERS` (data workers, default 6), `SMALL_DIR` (where readers go) and `DISTILL_ARGS`
(anything else for `train/distill.py`, such as `--bs 128` if a GPU runs out of memory).

## Round 2: close the gap on real photos

Round 1 small readers beat the big ones on practice images but found 60% of Kannada
words on real signs against 67%. Round 2 starts from each round 1 reader and trains
20,000 more steps on words drawn onto pieces of real street photos (the 86 test photos
are left out), with more blur, low resolution and JPEG damage, and for Kannada a larger
share of real word crops. It keeps the save that does best on practice images and on 400
held-out real Kannada crops together. Round 1 stays where it is.

```bash
cd /common/users/$USER/reading-aid
git pull
bash cluster/submit_round2.sh
```

This queues six training jobs (about 1 to 2 hours each, 4 at a time) and a scoring job
that starts by itself when they end and adds the round 2 readers to the existing report.

**Paste back** when `squeue -u $USER` shows nothing left:

```bash
grep -h SUMMARY slurm-logs/ra-round2-*.out
cat results/harness/REPORT.md
```

## The Android app

Builds on the login node in about 10 minutes the first time, with the round 2 readers
inside (round 1 if round 2 isn't there). The first run downloads Java 17 if the node has
none, and the Android SDK, and shows Google's Android SDK licence: read it, and type `y`
if you agree. It then scores the app's own reading code on the 32 unseen Bengaluru signs.

```bash
cd /common/users/$USER/reading-aid
git pull
bash cluster/build_app.sh
```

**Paste back:** the last few lines (the app's size and the `kn kotlin recall=...` line).

Then, on your Mac: `scp <netid>@ilab1.cs.rutgers.edu:/common/users/<netid>/reading-aid-work/reading-aid.apk ~/Downloads/`
and send the file to your Android phone (for example by Google Drive or a USB cable). On the
phone, opening it asks you to allow installing apps from that source.
