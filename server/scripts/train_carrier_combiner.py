"""Fit a logistic regression combiner over the hand-crafted features
(ring score, side tag, defender proximity, tag type) instead of hand-tuned
multiplicative weights. Trained on the human-reviewed annotation-sourced
batch; the golden dataset stays held out entirely for evaluation.

Usage:
    python scripts/train_carrier_combiner.py --train results/features_train.csv \
        --val results/features_val.csv --out models/carrier_combiner.json
"""
import argparse
import csv
import json

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

BASE_FEATURES = ["ring_score", "ball_score", "is_attacker", "is_defender", "defender_proximity",
                 "tag_pass_throw", "tag_pass_catch", "tag_tackle", "tag_move"]
MOTION_FEATURES = ["motion_speed"]
JERSEY_FEATURES = ["jersey_score"]


def load(path, features):
    X, y = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            X.append([float(row[k]) for k in features])
            y.append(int(row["label"]))
    return X, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--with-motion", action="store_true",
                     help="add motion_speed to the feature set (needs features_*.csv "
                          "generated with extract_training_features.py --with-motion)")
    ap.add_argument("--with-jersey", action="store_true",
                     help="add jersey_score to the feature set (needs features_*.csv "
                          "generated with extract_training_features.py --with-jersey)")
    args = ap.parse_args()

    features = BASE_FEATURES.copy()
    if args.with_motion:
        features += MOTION_FEATURES
    if args.with_jersey:
        features += JERSEY_FEATURES

    X_train, y_train = load(args.train, features)
    X_val, y_val = load(args.val, features)
    print(f"train: {len(X_train)} rows, {sum(y_train)} positive")
    print(f"val:   {len(X_val)} rows, {sum(y_val)} positive")

    clf = LogisticRegression(class_weight="balanced", max_iter=1000)
    clf.fit(X_train, y_train)

    val_probs = clf.predict_proba(X_val)[:, 1]
    print(f"val AUC: {roc_auc_score(y_val, val_probs):.3f}")

    print("\nLearned coefficients:")
    for name, coef in zip(features, clf.coef_[0]):
        print(f"  {name:<18} {coef:+.3f}")
    print(f"  {'intercept':<18} {clf.intercept_[0]:+.3f}")

    model = {"features": features, "coef": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0])}
    with open(args.out, "w") as f:
        json.dump(model, f, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
