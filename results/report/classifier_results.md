# Classifier and evaluation results (Mustafa)

Run on 2026-12-06 from Kalen's landmark CSVs with the shared split `results/splits/split.csv`
(51,946 train / 17,395 test / 2,659 gap images). Classifiers train on normal-light detected frames
only. Source tables: `results/tables/ablation_*.csv`, `eval_summary.csv`, `perclass_*.csv`,
`confused_*.csv`, `classical_baseline_*.csv`. Figures (ablation charts, preprocessing heatmap,
per-letter F1, confusion matrices) are in `results/report/classifier/`; regenerate them with
`python scripts/plot_results.py --out results/report/classifier --perclass results/tables/perclass_<tag>.csv`.

Three numbers are reported for every test set:
- **detection**: share of test images where MediaPipe found a hand
- **accuracy**: correct / detected frames
- **end-to-end**: correct / all test images (a missed detection counts as wrong)

## 1. Final pipeline

**gamma 2.5 preprocessing -> `combined` features (113 values) -> RBF SVM (C=10, gamma=scale), with x mirrored for a left-handed signer.**

| Stage | Choice | Why |
|---|---|---|
| Preprocessing | `gamma_2_5` | Highest end-to-end accuracy in normal light (81.0% vs 73.6% with none), entirely from detection (82.9% vs 75.4%). It is also the fastest variant (39.9 FPS est.). |
| Features | `combined` | 98.1% on detected frames vs 97.6% (`norm`) and 97.7% (`eng`); also the best at every dark level. |
| Classifier | SVM | 97.6% vs 95.9% k-NN and 97.7% MLP on `norm`; fits in 4 s (MLP 28 s). Tuning with GroupKFold picked C=100 and changed nothing (98.0% vs 98.1%), so the defaults are kept. |
| Mirroring | flip x for Lucas | 46.5% vs 20.9% on his detected webcam frames. |

Two caveats on this choice:
- In dim light `gaussian_5` is better than gamma 2.5 (67.4% vs 56.2% end-to-end at `dark_mild`,
  23.6% vs 2.9% at `dark_moderate`). Gamma 2.5 is only strong in the dimmed-without-noise control (74.9%).
  Those are `norm` numbers; with `combined` features the gap is the same (section 4).
- On the webcam frames gamma 2.5 lost 5 of Lucas's 24 normal-light frames (19/24 detected, 24/24 dim),
  while no preprocessing detected all 48. For the demo, try `models/asl_classifier_none.joblib` as
  well if hands drop out in a bright room.

## 2. Per variant and lighting (features `norm`, SVM)

Each cell is detection / accuracy / end-to-end. Blank = Kalen did not run that dark level.

| Variant | normal | dark_mild | dark_moderate | dark_severe | dark_moderate_nonoise |
|---|---|---|---|---|---|
| none | 75.4 / 97.6 / 73.6 | 59.7 / 95.9 / 57.2 | 6.6 / 83.9 / 5.6 | 0.1 / 78.6 / 0.1 | 35.7 / 88.1 / 31.4 |
| gaussian_5 | 79.2 / 97.3 / 77.0 | 71.3 / 94.5 / 67.4 | 28.2 / 83.7 / 23.6 | 0.7 / 66.9 / 0.5 | 32.1 / 85.2 / 27.4 |
| median_3 | 78.8 / 97.8 / 77.1 | 68.7 / 94.7 / 65.1 | 20.1 / 84.2 / 16.9 | 0.6 / 89.0 / 0.5 | 34.7 / 85.1 / 29.5 |
| gamma_1_5 | 81.7 / 97.8 / 80.0 | | | | |
| gamma_2_5 | 82.9 / 97.7 / 81.0 | 58.9 / 95.4 / 56.2 | 3.6 / 82.2 / 2.9 | 0.0 / n/a / 0.0 | 77.4 / 96.8 / 74.9 |
| clahe_2 | 62.8 / 97.0 / 60.9 | | | | |

Accuracy on detected frames is 97-98% for every variant in normal light, so the end-to-end
differences between variants are detection differences. In `dark_severe` almost nothing is
detected (0-0.7%), so its accuracy column rests on at most ~120 frames and should not be compared.

### Speed (normal light, ms per image; preprocessing and MediaPipe times are Kalen's)

| Variant | preprocess | MediaPipe | features | SVM predict | total | FPS est. |
|---|---|---|---|---|---|---|
| none | 0.002 | 26.2 | 0.004 | 1.41 | 27.6 | 36.3 |
| gaussian_5 | 0.067 | 38.6 | 0.004 | 1.76 | 40.4 | 24.7 |
| median_3 | 0.065 | 40.9 | 0.002 | 0.58 | 41.5 | 24.1 |
| gamma_1_5 | 0.159 | 40.9 | 0.002 | 0.54 | 41.6 | 24.1 |
| gamma_2_5 | 0.096 | 24.4 | 0.002 | 0.58 | 25.1 | 39.9 |
| clahe_2 | 0.560 | 36.3 | 0.005 | 0.55 | 37.4 | 26.8 |

MediaPipe is 95%+ of the time in every row. The SVM predict time moved between 0.5 and 1.8 ms
depending on what else the machine was doing, so treat the classifier cost as "about 1 ms".

## 3. Stage-by-stage ablations (variant `none`, one stage changed at a time)

| Stage | Setting | Accuracy (normal) | End-to-end (normal) | Accuracy (dark_mild) |
|---|---|---|---|---|
| Normalization | raw | 94.2% | 71.0% | 90.6% |
| | norm | 97.6% | 73.6% | 95.9% |
| | norm_rot | 97.2% | 73.3% | 94.8% |
| Features | norm | 97.6% | 73.6% | 95.9% |
| | eng | 97.7% | 73.7% | 95.3% |
| | combined | 98.1% | 74.0% | 96.5% |
| Classifier | k-NN | 95.9% | 72.3% | 93.1% |
| | SVM | 97.6% | 73.6% | 95.9% |
| | MLP | 97.7% | 73.7% | 95.3% |

Normalization is the stage that matters (+3.4 points over raw coordinates). Rotation
normalization does not help. Feature and classifier choices move accuracy by about half a point.

## 4. Final pipeline across lighting (gamma_2_5 / combined / SVM)

| Test set | Images | Detected | Accuracy | End-to-end |
|---|---|---|---|---|
| Kaggle normal | 17,395 | 14,424 (82.9%) | 98.1% | 81.3% |
| dark_mild | 17,395 | 10,247 (58.9%) | 95.9% | 56.5% |
| dark_moderate | 17,395 | 623 (3.6%) | 83.9% | 3.0% |
| dark_severe | 17,395 | 0 | n/a | 0.0% |
| dark_moderate_nonoise | 17,395 | 13,465 (77.4%) | 97.1% | 75.1% |
| Webcam, no flip | 48 | 43 (89.6%) | 20.9% | 18.8% |
| Webcam, flip x | 48 | 43 (89.6%) | 46.5% | 41.7% |

### Same features and classifier on `gaussian_5` (gaussian_5 / combined / SVM)

| Test set | Images | Detected | Accuracy | End-to-end | gamma_2_5 end-to-end |
|---|---|---|---|---|---|
| Kaggle normal | 17,395 | 13,772 (79.2%) | 97.4% | 77.1% | 81.3% |
| dark_mild | 17,395 | 12,407 (71.3%) | 95.1% | 67.8% | 56.5% |
| dark_moderate | 17,395 | 4,911 (28.2%) | 83.3% | 23.5% | 3.0% |
| dark_severe | 17,395 | 124 (0.7%) | 76.6% | 0.5% | 0.0% |
| dark_moderate_nonoise | 17,395 | 5,592 (32.1%) | 86.2% | 27.7% | 75.1% |

`combined` features do not change the picture from section 2: they add 0.1-0.4 points to
`gaussian_5` and the variants keep the same order. Gamma 2.5 wins in normal light (+4.2 points)
and when the image is dim but clean; `gaussian_5` wins as soon as the dark image is noisy
(+11.3 points at `dark_mild`, +20.5 at `dark_moderate`). There is no webcam CSV for `gaussian_5`,
so it has no webcam row.

Not run: training on dark images. The dark landmark CSVs hold the test images only
(`extract_landmarks.py --only-split test`), so there are no dark training frames to fit on.

## 5. Per-letter results and the M/N caveat (Kaggle normal, final pipeline)

Lowest F1: N 0.86, M 0.89, U 0.94, R 0.96. All other letters are 0.975 or higher.
Most frequent errors: N->M 36, M->N 31, Q->P 17, T->A 16, R->U 9, U->R 9.

M and N need a caveat. MediaPipe detects only 58% of M images and 47% of N images (most other
letters 82-98%), so:
- they have about half the training and test frames of other letters (372 M and 302 N test frames vs 441-704);
- the frames that survive are not a random sample of M and N, so 0.86-0.89 is F1 on the hands MediaPipe
  could find, not on M and N in general. End-to-end, fewer than half of N images are both detected and classified correctly.

## 6. Classical baseline comparison (Bibek)

`scripts/train_classical_baseline.py` uses the shared split and counts segmentation failures as
wrong, so it reports an end-to-end accuracy on the same test images. Its default is six letters
only, so it was run both ways:

| Letters | Baseline end-to-end | Landmark pipeline end-to-end |
|---|---|---|
| All 24 (`--letters A B ... Y`) | 45.4% | 81.3% |
| A E M N S T (script default) | 55.5% | 71.3% |

The six-letter landmark number is the final pipeline trained and tested on those six letters only
(`train_eval.py --variant gamma_2_5 --features combined --classifier svm --letters A E M N S T`):
4,350 test images, 3,199 detected (73.5%), 96.9% accuracy on detected frames. The gap to the
baseline is smaller here (16 points vs 36) because this group contains M and N, the two letters
MediaPipe misses most; on detected frames the landmark classifier is still at 96.9%.

Use the 24-letter row for the headline comparison. The skin mask never failed (detection 100% on all 17,395
test images), so the baseline's whole error is classification, while the landmark pipeline's is
mostly detection.

## 7. Webcam gap vs. Kaggle

98.1% on detected Kaggle frames falls to 46.5% on detected webcam frames, even with the correct
mirroring. No feature mode or classifier closed this: across `none`/`gamma_2_5`, four feature modes
and SVM/MLP, webcam accuracy ranged 35-52% on detected frames, and with 48 frames one frame is
2 points, so those differences are not meaningful. What can be said:
- the webcam set is one signer, one frame per letter, in two lighting conditions;
- the Kaggle set is one signer and one camera, so the classifier has only ever seen one hand, one
  viewpoint and one signing style;
- the split protects against near-duplicate frames, not against this; the Kaggle test number is
  an estimate for more frames of the same person, not for a new person.

## 8. Normalization spike check (for Pranav)

`feature_modes.normalize` scales by the wrist-to-middle-MCP length in the image plane. When the
palm points at the camera that length is near zero and the features blow up.
- No NaN or inf in any CSV (72,000-row `none` and `gamma_2_5`, dark, webcam).
- `none`: 136 of 55,368 detected rows have a normalized value above 10 (max 103; the typical row
  maximum is 1.8). 125 of the 136 are M or N.
- Effect, `none` / SVM, same split:

| Scale | Features | Accuracy | M and N accuracy | Rows with palm < 0.08 |
|---|---|---|---|---|
| xy palm length (current) | norm | 97.64% | 84.9% | 74.9% |
| 3D palm length | norm | 97.55% | 89.4% | 88.6% |
| largest xy distance from wrist | norm | 97.74% | 88.4% | 89.2% |
| xy palm length (current) | combined | 98.12% | 86.2% | 73.1% |
| 3D palm length | combined | 98.13% | 89.1% | 85.6% |
| largest xy distance from wrist | combined | 98.33% | 88.6% | 88.6% |

Overall accuracy barely changes, but M and N gain 3-4 points with a stable scale. All results
above use the current code unchanged; switching the scale is a one-line change and would need the
experiments re-run (about 20 minutes).
