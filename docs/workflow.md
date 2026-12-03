# Kinesis workflow

Kinesis recognizes seven webcam poses with a ResNet18 classifier and controls a
local VLC playlist after gesture confirmation. The current working checkpoint is
`checkpoints/adapted-full-dataset-v4-29061396/best.pt` (epoch 16).

The assignment evidence and writing notes are in
[`report_handoff/START_HERE.md`](report_handoff/START_HERE.md). Its status file
records the completed ResNet/YOLO comparison and paired CPU timing evidence.

## Run locally

Run commands from the repository root. The application uses Python 3.11 or newer;
the tested Ubuntu CPU environment is recorded in `requirements-cpu.lock.txt`.
VLC and `gdbus` are system dependencies (`vlc` and `libglib2.0-bin` on Ubuntu).

For a new local environment:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
.venv/bin/python -m pip install -r requirements.txt
```

A fresh clone also needs the trained checkpoint supplied separately. Dataset
images are needed for preparation, training and evaluation, but not for the demo.

Close other VLC instances, launch `vlc --dbus`, and add at least two songs to its
playlist. Then run:

```bash
.venv/bin/python -m src.inference.webcam \
  --checkpoint checkpoints/adapted-full-dataset-v4-29061396/best.pt \
  --control --player vlc
```

Omit `--control --player vlc` for prediction preview only. Use `--dry-run` to
exercise gesture confirmation without sending media commands. `--list-players`
lists available player names; it does not require a checkpoint.

Lower your hand until the panel says **Ready**. Hold a gesture, wait for its
command, then return to idle. Keep the Kinesis window focused for keyboard input.
**Space** suspends/resumes gesture control; **Q** or **Esc** closes the application.

| Class | Pose | Action |
| --- | --- | --- |
| idle | Neutral / hand lowered | Arm controls; no media action |
| play | Thumbs up | Play / resume |
| pause | Open palm | Pause |
| next | Two raised fingers / peace | Next track |
| previous | One raised index finger | Previous track |
| mute | Finger to lips | Mute the selected player |
| unmute | OK sign | Restore volume saved by Kinesis before mute |

Default confirmation requires 80% confidence, a 20-point lead over the second
class, at least four consecutive qualifying frames over 0.6 seconds, and a
1.5-second action cooldown. Three idle frames over 0.35 seconds rearm controls.
A held gesture fires once. Frame gaps reset confirmation; player errors suspend
controls. These rules reduce flicker and repeated commands, but cannot correct a
consistently misclassified pose. The app does not record camera frames.

## Source layout

- `src/data/`: capture, audits, frozen split preparation and shared preprocessing.
- `src/models/`: ResNet18 loading and classification metrics.
- `src/inference/`: webcam preview and the music-control entry point.
- `src/control/`: gesture confirmation, command dispatch and VLC integration.
- `experiments/`: training and checkpoint evaluation commands.
- `nibi/`: the existing Slurm setup and submission scripts.
- `tests/`: data, model input, gesture and media-control checks.

`requirements.txt` covers the local application and analysis tools.
`requirements-training.txt` contains the smaller cluster training dependencies.
The CPU lock file records the tested environment; it is not the CUDA environment
used on Nibi.

## Dataset and experiment state

The current frozen manifests are in `data/processed/dataset-v4`. Public splits
use participant grouping. Custom data retains all 1,625 curated images and uses
class/session-stratified capture groups with a target 70/15/15 split. The v4
extension preserves all earlier v3 assignments and adds 881 curated captures.

| Source | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| HaGRID | 22,328 | 4,717 | 4,787 |
| Custom | 1,139 | 248 | 238 |
| Combined | 23,467 | 4,965 | 5,025 |

The custom captures include two people taking turns, as clarified by the project
author on December 3, 2026. Both were recorded under the shared participant ID
`P001`; the manifests count recorded IDs and do not identify the person in each
image. Report two contributors, while explaining that evaluation concerns familiar
recording conditions with sessions mixed across splits and no enforced separation
by person. Similar-frame grouping reduces overlap but cannot remove all
within-session correlation. The revised partition reuses images from earlier
experiments; it is not a fresh external blind test. Frozen metadata retains the
original one-participant description for checksum reproducibility; this note
corrects its interpretation for the report.

The baseline uses public training data. The adapted model adds custom training
images with 20% sampling mass within each class. Both start from ImageNet weights;
checkpoints are selected using mean public/custom validation macro F1. Full test
results and per-class metrics are retained locally in
`data/processed/test_results_v3/` and `data/processed/test_results_v4/`.
Earlier datasets and genuine training runs are
retained for the project record.

The original training/evaluation commands still default to dataset-v3; pass
`--manifest-dir data/processed/dataset-v4` explicitly for the current dataset.
The YOLO submission wrapper defaults to v4. The preparation helpers refuse
to overwrite existing dataset directories. See each command's `--help` before
preparing a new version. Nibi scripts keep application writes beneath
`/scratch/aeon/kinesis`; the GPU account used for the completed runs is
`def-dayem_gpu`. The archive packager was retired; transfers use ordinary SSH/rsync.

## Checks

```bash
.venv/bin/python -m unittest discover -s tests -v
```

The real VLC test is opt-in and uses temporary silent tracks routed to ALSA's null
sink. Run it inside its own D-Bus session:

```bash
/usr/bin/dbus-run-session -- env KINESIS_TEST_PRIVATE_BUS=1 \
  .venv/bin/python -m unittest discover -s tests -p test_vlc_integration.py -v
```

Private datasets, capture manifests, checkpoints, face-containing inspection
images and generated diagnostics stay local and are excluded from Git. Share a
checkpoint separately when another machine needs to run the demo.
