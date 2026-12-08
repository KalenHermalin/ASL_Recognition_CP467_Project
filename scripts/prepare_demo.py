"""Prepare the hand model and letter classifier."""
import argparse
from pathlib import Path

from asl.config import DATA_DIR, LANDMARK_DIR, PREPROCESS_VARIANTS
from asl.webcam_classifier import DEMO_MODEL_PATH, ensure_hand_model, train_demo
from asl.feature_modes import FEATURE_MODES
from asl.splits import DEFAULT_SPLIT_PATH


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="normal-light landmarks (default: full CSV if present, otherwise bundled sample)")
    parser.add_argument("--sample", action="store_true", help="use the bundled sample even if the full CSV exists")
    parser.add_argument("--variant", choices=PREPROCESS_VARIANTS, default="gamma_2_5")
    parser.add_argument("--features", choices=FEATURE_MODES, default="combined")
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT_PATH)
    parser.add_argument("--out", type=Path, default=DEMO_MODEL_PATH)
    parser.add_argument("--skip-download", action="store_true", help="train the classifier only")
    args = parser.parse_args()
    if args.csv and args.sample:
        parser.error("Choose --csv or --sample")
    full_csv = LANDMARK_DIR / f"landmarks_{args.variant}.csv"
    sample_csv = DATA_DIR / "samples" / f"landmarks_{args.variant}_sample.csv"
    csv_path = args.csv or (sample_csv if args.sample or not full_csv.is_file() else full_csv)
    if not csv_path.is_file():
        parser.exit(1, f"Missing landmarks: {csv_path}\nUse --csv to specify a landmark CSV.\n")
    if not args.split.is_file():
        parser.exit(1, f"Missing shared train/test split: {args.split}\n")
    if not args.skip_download:
        ensure_hand_model()
    print(f"Training source: {csv_path}", flush=True)
    bundle = train_demo(csv_path, args.out, args.variant, args.features, args.split)
    print(f"Using {bundle['feature_count']} {args.features} features.")
    print(f"Saved {args.out}\nReady. Run demo.py to open your webcam.")


if __name__ == "__main__":
    main()
