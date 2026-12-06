"""Train the final classifier and save it for the live demo (models/asl_classifier.joblib).

Usage: python scripts/export_model.py --variant none --features norm --classifier svm
         [--all-data] [--flip-x] [--tune] [--out PATH] [--sample]
By default the model is fit on the TRAIN split only, so it is the same model the report's
numbers describe. --all-data also uses the test and gap frames (more data for the demo, but
then no held-out Kaggle number applies to that file).
Load it with asl.predict.Predictor (see that module).
Author: Mustafa Qasim
"""
import argparse

from asl.classifiers import CLASSIFIERS, fit_classifier
from asl.config import PREPROCESS_VARIANTS
from asl.data import attach_split, get_split, load_landmarks, train_test
from asl.feature_modes import FEATURE_MODES, build_features
from asl.predict import DEFAULT_MODEL_PATH, save_model


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", default="none", choices=PREPROCESS_VARIANTS)
    ap.add_argument("--features", default="norm", choices=FEATURE_MODES)
    ap.add_argument("--classifier", default="svm", choices=CLASSIFIERS)
    ap.add_argument("--all-data", action="store_true", help="fit on every detected frame, not just train")
    ap.add_argument("--flip-x", action="store_true", help="demo default: mirror the hand before features")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--split")
    ap.add_argument("--out", default=str(DEFAULT_MODEL_PATH))
    args = ap.parse_args()

    df = load_landmarks(args.variant, "normal", args.sample)
    df = attach_split(df, get_split(df, args.sample, args.split))
    train, _ = train_test(df)
    fit_on = df[df["detected"] == 1] if args.all_data else train
    groups = fit_on["label"] + "_" + fit_on["block"].astype(str)
    model, best = fit_classifier(args.classifier, build_features(fit_on, args.features, mirror=False),
                                 fit_on["label"].to_numpy(), groups=groups, tune=args.tune)
    out = save_model(model, args.out, variant=args.variant, features=args.features,
                     classifier=args.classifier, flip_x=args.flip_x, n_train=len(fit_on),
                     trained_on="all detected frames" if args.all_data else "train split",
                     best_params=best)
    print(f"saved {out}  ({args.variant} / {args.features} / {args.classifier}, "
          f"{len(fit_on)} frames, flip_x={args.flip_x})")


if __name__ == "__main__":
    main()
