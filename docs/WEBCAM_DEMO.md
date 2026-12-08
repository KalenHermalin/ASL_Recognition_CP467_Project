# ASL Webcam Demo

Recognizes 24 static ASL letters using MediaPipe hand landmarks and an SVM.
J and Z are excluded because they require motion.

## Setup and run

Requires 64-bit Python 3.10–3.12. The commands below use Python 3.12.
Run them from the repository root, where `demo.py` is located.
The launcher uses `src/asl/webcam_classifier.py` for training and prediction helpers.

| Platform | Setup | Start camera |
| --- | --- | --- |
| Windows | `py -3.12 demo.py --setup` | `py -3.12 demo.py` |
| macOS / Linux | `python3.12 demo.py --setup` | `python3.12 demo.py` |

Setup creates `.venv-demo`, installs dependencies, downloads the hand model,
trains the classifier, and checks model loading. Internet is needed for setup.
Create the environment separately on each computer.

Allow camera access when prompted. Close other camera applications if the camera
cannot open. To select another camera, add `--camera 1` to the launch command.

## Controls

Click the preview window to enable keyboard controls. Keep one hand fully in view
and hold each sign steady.

| Key | Action |
| --- | --- |
| `H` | Switch signing hand. Default is LEFT. |
| `S` | Toggle landmarks |
| `M` | Mirror the preview |
| `Q` / Escape | Quit |

The signing-hand setting controls landmark correction. Preview mirroring only
changes the display.

## Training data and models

Training uses detected TRAIN rows from `results/splits/split.csv`.
The default input is `data/landmarks/landmarks_gamma_2_5.csv`. If it is unavailable,
setup uses the bundled gamma sample. Add `--sample` to the setup command to select
the sample explicitly.

The default pipeline uses gamma 2.5 preprocessing and the 113-feature `combined`
mode from `asl.feature_modes.build_features`. The classifier is saved to
`models/webcam_demo.joblib`. Rerun setup after changes to the feature code or
scikit-learn version.

Add `--check` to the launch command to check model loading without opening a camera.
For training options, run `python scripts/prepare_demo.py --help` in an environment
with the project installed.
