"""Train a Random Forest sign classifier from data/<label>.npy files."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from common import FEATURE_COUNT


def load_dataset(data_dir: Path):
    features, labels = [], []

    for path in sorted(data_dir.glob("*.npy")):
        samples = np.load(path)
        if samples.ndim != 2 or samples.shape[1] != FEATURE_COUNT:
            print(f"Skip {path.name}: expected (*, {FEATURE_COUNT}), got {samples.shape}")
            continue
        label = path.stem.replace("_", " ")
        features.append(samples.astype(np.float32))
        labels.extend([label] * len(samples))
        print(f"{label}: {len(samples)} samples")

    if len(features) < 2:
        raise SystemExit("Kam az kam 2 signs ka data chahiye. Pehle collect_data.py chalao.")

    return np.vstack(features), np.asarray(labels)


def make_model() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the sign classifier")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--model", default="model.pkl")
    args = parser.parse_args()

    x, y = load_dataset(Path(args.data_dir))
    _, counts = np.unique(y, return_counts=True)
    if counts.min() < 10:
        raise SystemExit("Har sign ke kam az kam 10 samples chahiye; 300 behtar hain.")

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    evaluation_model = make_model()
    evaluation_model.fit(x_train, y_train)
    predictions = evaluation_model.predict(x_test)
    print(f"\nValidation accuracy: {accuracy_score(y_test, predictions):.2%}")
    print(classification_report(y_test, predictions, zero_division=0))

    # Train the shipped model on all collected samples.
    final_model = make_model()
    final_model.fit(x, y)

    with open(args.model, "wb") as file:
        pickle.dump(
            {"model": final_model, "labels": list(final_model.classes_)},
            file,
        )
    print(f"Model saved -> {args.model}")
    print("Signs:", ", ".join(final_model.classes_))


if __name__ == "__main__":
    main()
