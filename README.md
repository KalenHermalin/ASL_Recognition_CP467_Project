# CP467 - Static Hand Sign Recognition with MediaPipe Hands

ASL fingerspelling (24 static letters) using MediaPipe Hands landmarks, compared against a
classical skin-segmentation baseline. Course: CP467 Image Processing & Recognition.

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_dataset.py     # one-time, needs a Kaggle API token
python scripts/extract_landmarks.py    # caches landmarks to data/landmarks/
```

## Landmark extraction (Kalen)
```bash
python scripts/extract_landmarks.py --variants none gamma_2_5            # full Kaggle run (72,000 images)
python scripts/extract_landmarks.py --letters A B C D E --limit 200      # quick subset (every Nth image)
python scripts/extract_landmarks.py --variants none gamma_2_5 \
       --lighting dark_mild dark_moderate --only-split test              # dark runs, test images only
python scripts/extract_landmarks.py --source webcam --variants none      # data/webcam/<person>/<letter>/
python scripts/check_handedness.py --csv data/landmarks/landmarks_webcam_none.csv
```
- Variants and lighting levels are defined in `src/asl/config.py` (`VARIANTS`, `LIGHTING_LEVELS`);
  `src/asl/lighting.py` makes the synthetic dark images (seeded per image, so every variant sees the same one).
- Output: `data/landmarks/landmarks_<variant>[_<lighting>].csv` (columns in `docs/SCHEMA.md`) plus
  `results/tables/detection_<tag>.csv` and `timing_<tag>.csv`. Existing CSVs are skipped unless `--overwrite`.
- `--only-split test` reads `results/splits/split.csv` (make it first with `scripts/make_split.py`) and
  only processes the test images. Use it for dark runs: classifiers train on normal light only, so
  dark CSVs need just the test images (about 8 minutes per run instead of 30). It is refused for normal light.
- Webcam CSVs are named `landmarks_webcam_<variant>.csv`; folder names under `data/webcam/` are the
  groups for the handedness check (for example `lucas_right/`, `lucas_left/`).
- Report figures: `python scripts/make_report_figures.py` (tables, heatmap, per-letter chart) and
  `python scripts/make_qualitative_figures.py` (sample outputs). Both write to `results/report/` and need
  the A-E subset runs (`data/landmarks_subset_A-E/`, `results/tables_subset_A-E/`), which are kept local.


## Landmark normalization + feature extraction (Pranav)
```bash
# Replace '<variant>' with the chosen dataset (none, gamma_2_5, webcam_none)
python scripts/normalization.py --csv data/landmarks/landmarks_<variant>.csv
python scripts/landmark_features.py --csv data/landmarks/landmarks_<variant>.csv

# Example
python scripts/normalization.py --csv data/landmarks/landmarks_none.csv
python scripts/landmark_features.py --csv data/landmarks/landmarks_none.csv

# Save test results (verify directory: results/report/normalization/)
python scripts/normalization.py --csv data/landmarks/landmarks_<variant>.csv --no-plot > results/report/normalization/normalization_<variant>.txt
python scripts/landmark_features.py --csv data/landmarks/landmarks_<variant>.csv > results/report/normalization/features_<variant>.txt
```
- Normalization and feature extraction are implemented in `src/asl/feature_modes.py`
  through `build_features(df, mode, mirror=None)`.
- Normalization includes wrist-centering, palm-based scaling, optional rotation
  and handedness correction.
- Feature modes: `raw` (63), `norm` (63), `norm_rot` (63), `eng` (50)
  and `combined` (113).
- Engineered features include joint angles, fingertip distances, palm and wrist
  distances, thumb placement and palm direction.
- Recorded webcam samples are mirrored based on calibrated signer groups.
  The optional `mirror` parameter allows manual correction during the live demo.
- Normalization and feature extraction tests passed on `none`, `gamma_2_5`
  and `webcam_none`, covering 116,366 detected landmark records.
- Use `--no-plot` to disable visualization in `normalization.py`.
- Test results are saved in `results/report/normalization/`

## Classifiers + evaluation (Mustafa)
```bash
python scripts/make_split.py             # ONE shared split -> results/splits/split.csv (baseline must use it too)
python scripts/train_eval.py --variant gamma_2_5 --features combined --classifier svm \
       --test-lighting normal dark_mild dark_moderate dark_severe
python scripts/run_ablations.py          # one stage at a time -> results/tables/ablation_<stage>.csv
python scripts/train_eval.py --variant none --features norm --classifier svm --webcam [--flip-x]
python scripts/plot_results.py           # figures from the ablation tables -> results/figures/ (git-ignored)
python scripts/plot_results.py --out results/report/classifier   # the copies kept in git for the report
python scripts/export_model.py --variant none --features norm --classifier svm   # -> models/asl_classifier.joblib
python -m pytest tests                   # (set PYTHONPATH=src if the package isn't pip-installed)
```
Add `--sample` to any of them (except `plot_results.py`) to run on the small CSVs in `data/samples/`.
- `--webcam` also tests the trained model on `data/landmarks/landmarks_webcam_<variant>.csv` (every
  frame, no split); `--flip-x` mirrors x on those landmarks first. Rows appear in the summary with
  `test_lighting` = `webcam` / `webcam_flipx`.
- `--letters A E M N S T` trains and tests on a subset of letters (to match the baseline's default six).
- `eval_summary.csv` keeps one row per configuration; re-running a configuration replaces its row.
- `--tune` grid-searches hyperparameters with GroupKFold on the train split (grouped by letter + block).
- Live demo: `export_model.py` (or `train_eval.py --save-model`) saves the fitted pipeline with its
  variant / feature mode / flip setting. Use it with
  ```python
  from asl.predict import Predictor
  with Predictor() as predictor:               # Predictor(flip_x=True) to mirror the hand
      out = predictor.predict(frame_bgr)       # {"label": "A" or None, "detected": bool, "result": LandmarkResult}
  ```
  The `.joblib` file is not in git (`models/` holds local files); run `export_model.py` once per machine.
- Split: blocks of 150 consecutive frames per letter (~25% test), 15-frame gap, seeded.
- Train on detected frames only; test keeps misses, so `detection_rate`, `accuracy` (detected
  frames) and `e2e_accuracy` (miss = wrong; compare this one against the baseline) are all reported.
- Normalization and feature extraction are provided by `src/asl/feature_modes.py`
  through `build_features(df, mode, mirror=None)`.
- Feature modes: `raw` (63), `norm` (63), `norm_rot` (63), `eng` (50)
  and `combined` (113).

### Evaluation results
Full tables, per-letter results and caveats: `results/report/classifier_results.md`.
- Final pipeline: `gamma_2_5` -> `combined` features -> SVM. Kaggle test, normal light: 82.9% detection,
  98.1% accuracy on detected frames, 81.3% end-to-end.
- Classical baseline on the same split and test images, all 24 letters
  (`python scripts/train_classical_baseline.py --letters A B C D E F G H I K L M N O P Q R S T U V W X Y`;
  the default is only A E M N S T): 45.4% end-to-end. On the six default letters: baseline 55.5%,
  landmark pipeline 71.3%.
- Dark test images: 56.5% end-to-end at `dark_mild`, 3.0% at `dark_moderate`, 0% at `dark_severe`;
  the loss is missed detections. `gaussian_5` holds up better in the dark (67.8% / 23.5% with the
  same features and classifier) but is 4 points lower in normal light (77.1%).
- Webcam (48 frames, one signer): 46.5% on detected frames with `--flip-x`, 20.9% without.
- M and N are detected in only 58% / 47% of images, so their per-letter scores describe the detected subset.


## Classical baseline (Bibek)
```bash
python scripts/train_classical_baseline.py
python scripts/train_classical_baseline.py --letters A E M N S T
```
- Uses the shared leak-safe train/test split and the same `A E M N S T` evaluation classes.
- Segments the hand with YCrCb skin-color thresholding, morphological opening/closing, and
  keeps the largest contour when it is large enough to plausibly be a hand.
- Extracts a fixed-size HOG descriptor, Hu moments, and contour geometry features
  (area ratio, aspect ratio, extent, and hull filling ratio).
- Trains a standardized, balanced linear SVM and counts segmentation failures as misses.
- Writes `results/tables/classical_baseline_{summary,per_class,confused}.csv` and
  `results/figures/classical_baseline_confusion.png`.

## Webcam data collection + live demo (Lucas)

Webcam images were collected for the 24 static letters under normal and dim lighting.
The live demo connects the shared preprocessing, landmark extraction, feature extraction
and classifier code to a webcam.

Windows:
```powershell
py -3.12 demo.py --setup
py -3.12 demo.py --check
py -3.12 demo.py
```

macOS / Linux:
```bash
python3.12 demo.py --setup
python3.12 demo.py --check
python3.12 demo.py
```

- Requires 64-bit Python 3.10–3.12. Run commands from the repository root.
- `--setup` creates `.venv-demo`, installs dependencies, downloads the MediaPipe
  hand model and trains the letter classifier. Internet is required for initial setup.
- Training uses detected training rows from the shared split. The full
  `landmarks_gamma_2_5.csv` is used when available; otherwise, setup uses the
  bundled sample. Add `--sample` to setup to select the sample explicitly.
- `--check` checks model loading without opening the camera.
- Each camera frame is centre-cropped, resized to 400 × 400 and processed using
  the saved preprocessing variant. MediaPipe finds 21 hand landmarks, which are
  passed through the shared normalization and feature extraction code.
- The default pipeline uses gamma 2.5 preprocessing, 113 combined features and
  an RBF SVM. The classifier is saved to `models/webcam_demo.joblib`.
- A letter is displayed when at least four of the last five predictions agree
  and the current prediction matches. The history clears when no hand is detected.
- Click the preview window before using the keyboard controls:
  - `H`: switch between left and right signing hands; default is left.
  - `S`: show or hide the hand landmarks.
  - `M`: mirror the preview without changing the classifier input.
  - `Q` or Escape: close the demo.
- Add `--camera 1` to select another camera or `--hand right` to start with the
  right hand selected. Allow camera access and close other applications using it.
- The demo processes frames locally without recording or uploading the video.
  J and Z are excluded because they require motion.
- `demo.py` is the launcher, `scripts/webcam_demo.py` handles the camera and display,
  and `src/asl/webcam_classifier.py` handles classifier training, loading and prediction.
- Recorded webcam images use `data/webcam/<person>/<letter>/` and can be processed
  using the webcam landmark extraction commands above.
- Further instructions are in [docs/WEBCAM_DEMO.md](docs/WEBCAM_DEMO.md).


## Layout
```
src/asl/       shared package (config, preprocessing, landmarks, normalization, features ...)
scripts/       runnable entry points (download, extract, train, evaluate)
data/          raw/ webcam/ landmarks/   (git-ignored, see .gitignore)
notebooks/     exploration
results/       figures/ and tables/ for the report
docs/          schema + notes
tests/
```

## Pipeline owners
- Data collection / webcam / demo: Lucas 
- Preprocessing + landmarks: Kalen 
- Normalization + features: Pranav 
- Baseline: Bibek 
- Classifiers + evaluation: Mustafa
