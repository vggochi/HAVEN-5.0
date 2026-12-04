"""Fit a word classifier with full clips and replays of what the webcam sends."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from app.services.libras_features import FRAMES_PER_SEQUENCE, frame_to_vector
from app.services.libras_model import word_features
from scripts.train_words import DISPLAY_LABELS, make_model


def movement(previous, current):
    before = {hand["handedness"]: hand["landmarks"] for hand in previous}
    distances = [0.0]
    for hand in current:
        if hand["handedness"] not in before:
            continue
        points = np.array([(p["x"], p["y"]) for p in hand["landmarks"]])
        old = np.array([(p["x"], p["y"]) for p in before[hand["handedness"]]])
        scale = np.linalg.norm(points[9] - points[0])
        if scale >= 1e-5:
            distances.append(np.linalg.norm(points - old, axis=1).mean() / scale)
    return max(distances)


def replay(frames, minimum_ticks, maximum_ticks=32):
    """Replay camera-module.js's automatic word capture on 10 Hz landmarks."""
    lead = []
    clip = None
    for tick, frame in enumerate(frames):
        hands = frame["hands"]
        if clip is None:
            if not hands:
                lead.clear()
            elif any(movement(old["hands"], hands) >= 0.25 for old in lead):
                clip = lead.copy()
                start = last_motion = tick
            else:
                lead = [*lead, frame][-3:]
        if clip is not None:
            if ((clip and movement(clip[-1]["hands"], hands) >= 0.12)
                    or (len(clip) >= 2 and movement(clip[-2]["hands"], hands) >= 0.21)):
                last_motion = tick
            clip.append(frame)
            elapsed = tick - start
            if len(clip) >= 8 and elapsed >= minimum_ticks and tick - last_motion >= 4:
                return clip
            if elapsed >= maximum_ticks:
                return None
    return None


def read_clips(folders, negative_folder, capture_ticks, version, maximum_ticks=32):
    clips = {}
    for folder in folders:
        for path in sorted(folder.glob("*.json")):
            match = re.fullmatch(r"(Sinalizador\d+)-\d+-\d+(.+?)_([1-5])RGB", path.stem)
            if match is None:
                raise SystemExit(f"Nome de gravação MINDS-Libras inválido: {path.name}")
            signer, label, repeat = match.groups()
            key = (signer, DISPLAY_LABELS.get(label, label), int(repeat))
            if key in clips:
                raise SystemExit(f"Gravação repetida: {path.name}")
            clips[key] = path

    for path in sorted(negative_folder.glob("*.json")):
        signer = path.stem.split("-")[0]
        clips[(signer, "Não identificado", path.stem)] = path

    def features(frames):
        return word_features(np.stack([frame_to_vector(f["hands"]) for f in frames]), version)

    for (signer, label, repeat), path in clips.items():
        frames = json.loads(path.read_text())
        vector, eligible = features(frames)
        captured = replay(frames, capture_ticks, maximum_ticks)
        camera_vector, camera_eligible = features(captured) if captured else (vector, False)
        yield signer, label, repeat, path.name, vector, eligible, camera_vector, camera_eligible


def choose_policy(scores, correct, eligible, known, unknown, minimum_confidence):
    confidence = scores.max(axis=1)
    margin = confidence - np.partition(scores, -2, axis=1)[:, -2]
    best = None
    for threshold in np.unique(np.append(confidence[known | unknown], minimum_confidence)):
        if threshold < minimum_confidence:
            continue
        for min_margin in (0.075, 0.10, 0.125, 0.15, 0.20):
            accepted = eligible & (confidence >= threshold) & (margin >= min_margin)
            total = int((accepted & known).sum())
            right = int((accepted & known & correct).sum())
            if total >= 4 and right / total >= 0.90 and not (accepted & unknown).any():
                ranking = (right, -total, threshold, min_margin)
                if best is None or ranking[:2] > best[:2]:
                    best = ranking
    if best is None:
        raise SystemExit("A calibração não atingiu 90% e zero aceites no conjunto de desconhecidos.")
    return {"threshold": float(best[2]), "min_margin": best[3]}


def evaluation(probabilities, classes, labels, eligible, policy, cohort, unknown_test):
    best = probabilities.argmax(axis=1)
    predictions = classes[best]
    top = np.sort(probabilities, axis=1)[:, -2:]
    accepted = eligible & (top[:, 1] >= policy["threshold"]) & (top[:, 1] - top[:, 0] >= policy["min_margin"])
    filtered = np.where(accepted, predictions, "Não identificado")
    ordered = [*classes, "Não identificado"]
    right = accepted & (predictions == labels) & cohort
    return {
        **policy,
        "clips": int(cohort.sum()),
        "argmax_correct": int(((predictions == labels) & cohort).sum()),
        "accepted": int((accepted & cohort).sum()),
        "correct": int(right.sum()),
        "words_correct": sorted(set(labels[right])),
        "unknown_clips": int(unknown_test.sum()),
        "unknown_accepted": int((accepted & unknown_test).sum()),
        "labels": ordered,
        "confusion_matrix": confusion_matrix(labels[cohort], filtered[cohort], labels=ordered).tolist(),
        "per_class": classification_report(labels[cohort], filtered[cohort], labels=ordered,
                                           output_dict=True, zero_division=0),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--landmarks", type=Path, nargs="+", required=True)
    parser.add_argument("--negative-landmarks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--feature-version", choices=(2, 3), type=int, default=3)
    parser.add_argument("--algorithm", choices=("extra-trees", "random-forest"), default="extra-trees")
    parser.add_argument("--capture-ticks", choices=(18, 22, 25), type=int, default=25)
    parser.add_argument("--maximum-ticks", choices=(32, 39), type=int, default=39)
    parser.add_argument("--minimum-confidence", type=float, default=0.25)
    args = parser.parse_args()
    if not 0 <= args.minimum_confidence <= 1:
        parser.error("--minimum-confidence deve estar entre 0 e 1.")

    rows = list(read_clips(args.landmarks, args.negative_landmarks, args.capture_ticks, args.feature_version,
                           args.maximum_ticks))
    groups, labels, repetitions, paths, full, visible, captured, camera_visible = zip(*rows)
    groups, labels, repetitions = map(np.array, (groups, labels, repetitions))
    full, captured = np.stack(full), np.stack(captured)
    visible, camera_visible = np.array(visible), np.array(camera_visible)
    unknown = labels == "Não identificado"
    validation = np.isin(groups, ["Sinalizador03", "Sinalizador04"])
    held_out = np.isin(groups, ["Sinalizador07", "Sinalizador09"])
    test = held_out & np.isin(repetitions, ["1", "2"])
    train = ~(validation | held_out | unknown)
    unknown_validation = unknown & np.isin(groups, ["INFORMANTE_1", "INFORMANTE_2", "INFORMANTE_3"])
    unknown_test = unknown & ~unknown_validation
    if any(set(labels[mask]) != set(labels[~unknown]) for mask in (train, validation, test)):
        raise SystemExit("Treino, calibração e teste devem cobrir as mesmas palavras.")
    if not unknown_validation.any() or not unknown_test.any():
        raise SystemExit("Forneça sinais fora do vocabulário de informantes distintos para calibração e teste.")

    model = make_model(args.algorithm).fit(
        np.vstack([full[train], captured[train & camera_visible]]),
        np.concatenate([labels[train], labels[train & camera_visible]]),
    )
    report = {
        "training_clips": int(train.sum()),
        "training_replays": int((train & camera_visible).sum()),
        "calibration_clips": int(validation.sum()),
        "capture_min_ms": args.capture_ticks * 100,
        "capture_max_ms": args.maximum_ticks * 100,
        "classifier": type(model).__name__,
        "feature_version": args.feature_version,
        "train_signers": sorted(set(groups[train])),
        "validation_signers": sorted(set(groups[validation])),
        "test_signers": sorted(set(groups[test])),
    }
    policies = {}
    for name, inputs, eligible in (("full", full, visible), ("camera", captured, camera_visible)):
        probabilities = model.predict_proba(inputs)
        correct = model.classes_[probabilities.argmax(axis=1)] == labels
        policy = choose_policy(probabilities, correct, eligible, validation, unknown_validation, args.minimum_confidence)
        policies[name] = policy
        report[f"{name}_calibration"] = evaluation(
            probabilities, model.classes_, labels, eligible, policy, validation, unknown_validation,
        )
        report[name] = evaluation(probabilities, model.classes_, labels, eligible, policy, test, unknown_test)
        report[f"{name}_new_repetition"] = evaluation(
            probabilities, model.classes_, labels, eligible, policy, test & (repetitions == "2"), unknown_test,
        )

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    joblib.dump({
        "model": model, "classes": list(model.classes_), "mode": "words", "frames": FRAMES_PER_SEQUENCE,
        "feature_version": args.feature_version, "dataset": "MINDS-Libras",
        "dataset_reference": "https://doi.org/10.5281/zenodo.4322984",
        "capture_min_ms": report["capture_min_ms"], "capture_max_ms": report["capture_max_ms"],
        **policies["full"], "camera_policy": policies["camera"],
        "samples": int(train.sum()), "signers": report["train_signers"],
        "validation_signers": report["validation_signers"], "test_signers": report["test_signers"],
        "source_videos": [name for name, keep in zip(paths, train) if keep],
    }, args.output, compress=3)
    for name in (*policies, "camera_calibration"):
        print(name, {key: report[name][key] for key in
                     ("threshold", "min_margin", "clips", "correct", "accepted", "unknown_accepted", "words_correct")})


if __name__ == "__main__":
    main()
