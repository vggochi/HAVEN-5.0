from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GroupShuffleSplit, LeaveOneGroupOut

FRAMES = 32
DISPLAY_LABELS = {"America": "América", "Maca": "Maçã"}
MARGIN = 0.10


def make_model():
    return ExtraTreesClassifier(
        n_estimators=400,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
        n_jobs=2,
    )


def split_for_evaluation(X, y, groups):
    vocabulary = set(y)
    splitter = GroupShuffleSplit(n_splits=100, test_size=0.25, random_state=42)
    for train, test in splitter.split(X, y, groups):
        if set(y[train]) == vocabulary and set(y[test]) == vocabulary:
            return train, test
    raise SystemExit("Não há divisão por sinalizante com todas as classes. Adicione vídeos balanceados.")


def score(model, X, y):
    probabilities = model.predict_proba(X)
    best = probabilities.argmax(axis=1)
    predictions = model.classes_[best]
    ordered = np.sort(probabilities, axis=1)
    return predictions, ordered[:, -1], ordered[:, -1] - ordered[:, -2], predictions == y


def choose_threshold(confidence, margins, correct):
    """Choose the broadest coverage with 90% precision on calibration signers."""
    candidates = np.unique(np.append(confidence, 0.60))
    results = []
    for threshold in candidates:
        accepted = (confidence >= threshold) & (margins >= MARGIN)
        count = int(accepted.sum())
        if count >= max(3, len(correct) // 10):
            results.append((float(correct[accepted].mean()), count, float(threshold)))
    reliable = [row for row in results if row[0] >= 0.90]
    if reliable:
        return max(reliable, key=lambda row: (row[1], row[0]))[2]
    return max(results)[2] if results else 0.60


def calibrate(X, y, groups):
    scores = []
    vocabulary = set(y)
    for train, validation in LeaveOneGroupOut().split(X, y, groups):
        if set(y[train]) != vocabulary:
            continue
        classifier = make_model().fit(X[train], y[train])
        scores.append(score(classifier, X[validation], y[validation])[1:])
    if not scores:
        return 0.60
    confidence, margins, correct = (np.concatenate(values) for values in zip(*scores))
    return choose_threshold(confidence, margins, correct)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="datasets/minds-libras/features.npz")
    parser.add_argument("--output", default="models/words.joblib")
    parser.add_argument("--allow-smaller-vocabulary", action="store_true")
    args = parser.parse_args()

    with np.load(args.features, allow_pickle=False) as data:
        X, y, groups = data["X"], data["y"].astype(str), data["groups"].astype(str)
        source_videos = [Path(name).name for name in data["paths"]] if "paths" in data else []

    y = np.array([DISPLAY_LABELS.get(label, label) for label in y])
    output = Path(args.output)
    if output.is_file() and not args.allow_smaller_vocabulary:
        current = joblib.load(output)
        missing = set(current["model"].classes_) - set(y)
        if missing:
            raise SystemExit(
                "O novo treino removeria sinais do modelo atual: " + ", ".join(sorted(missing))
                + ". Use --output para salvar o modelo separadamente."
            )

    if len(set(y)) < 2 or len(X) < 10 or len(set(groups)) < 3:
        raise SystemExit("Use pelo menos duas classes, 10 vídeos e três sinalizantes identificados.")

    train, test = split_for_evaluation(X, y, groups)
    threshold = calibrate(X[train], y[train], groups[train])

    evaluation_model = make_model().fit(X[train], y[train])
    predictions, confidence, margins, correct = score(evaluation_model, X[test], y[test])
    accepted = (confidence >= threshold) & (margins >= MARGIN)
    summary = {
        "holdout_accuracy": float(accuracy_score(y[test], predictions)),
        "holdout_samples": int(len(test)),
        "holdout_accepted": int(accepted.sum()),
        "holdout_correct_accepted": int((correct & accepted).sum()),
    }
    print("Sinalizantes de treino e calibração cruzada:", sorted(set(groups[train])))
    print("Sinalizantes de teste:", sorted(set(groups[test])))
    print("Limiar:", threshold)
    print(summary)
    print(classification_report(y[test], predictions, zero_division=0))

    final_model = make_model().fit(X, y)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".tmp")
    joblib.dump({
        "model": final_model,
        "classes": list(final_model.classes_),
        "mode": "words",
        "frames": FRAMES,
        "feature_version": 1,
        "dataset": "MINDS-Libras",
        "threshold": threshold,
        "test_signers": sorted(set(groups[test])),
        "samples": int(len(y)),
        "source_videos": source_videos,
        "signers": sorted(set(groups)),
        **summary,
    }, temp, compress=3)
    temp.replace(output)
    print(f"Modelo salvo em: {output}")


if __name__ == "__main__":
    main()
