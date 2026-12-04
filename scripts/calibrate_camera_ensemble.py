"""Blend compatible trusted artifacts and calibrate on reserved recordings."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np

from app.services.libras_ensemble import WordEnsemble
from scripts.train_camera_words import choose_policy, evaluation, read_clips


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--focused", type=Path, required=True)
    parser.add_argument("--landmarks", type=Path, nargs="+", required=True)
    parser.add_argument("--negative-landmarks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    base, focused = joblib.load(args.base), joblib.load(args.focused)
    for field in ("mode", "feature_version", "capture_min_ms", "capture_max_ms", "signers"):
        if base[field] != focused[field]:
            raise SystemExit(f"Artefatos incompatíveis em {field}.")
    model = WordEnsemble([base["model"], focused["model"]], [.25, .75])
    rows = list(read_clips(args.landmarks, args.negative_landmarks, base["capture_min_ms"] // 100,
                           base["feature_version"], base["capture_max_ms"] // 100))
    groups, labels, repetition, _, full, full_ok, camera, camera_ok = zip(*rows)
    groups, labels, repetition = map(np.array, (groups, labels, repetition))
    validation = np.isin(groups, base["validation_signers"])
    test = np.isin(groups, base["test_signers"])
    negatives_validation = np.isin(groups, ["INFORMANTE_1", "INFORMANTE_2", "INFORMANTE_3"])
    negatives_test = (labels == "Não identificado") & ~negatives_validation
    if set(model.classes_) != set(labels[test]) or not negatives_validation.any() or not negatives_test.any():
        raise SystemExit("O teste precisa incluir as classes treinadas e os dois grupos de desconhecidos.")

    camera_scores = model.predict_proba(np.stack(camera))
    correct = model.classes_[camera_scores.argmax(axis=1)] == labels
    camera_ok = np.array(camera_ok)
    camera_policy = choose_policy(camera_scores, correct, camera_ok, validation, negatives_validation, 0.25)
    full_scores = base["model"].predict_proba(np.stack(full))
    full_policy = {key: base[key] for key in ("threshold", "min_margin")}
    report = {
        "camera_weights": list(model.weights),
        "base_training_clips": base["samples"],
        "focused_training_clips": focused["samples"],
        "train_signers": base["signers"],
        "validation_signers": base["validation_signers"],
        "test_signers": base["test_signers"],
        "capture_min_ms": base["capture_min_ms"],
        "capture_max_ms": base["capture_max_ms"],
    }
    for name, scores, eligible, policy in [
        ("camera", camera_scores, camera_ok, camera_policy),
        ("full", full_scores, np.array(full_ok), full_policy),
    ]:
        for tag, cohort in (
            ("common", test & np.isin(repetition, ["1", "2", "3"])),
            ("third", test & (repetition == "3")),
            ("focused", test & np.isin(repetition, ["4", "5"])),
        ):
            if cohort.any():
                report[f"{name}_{tag}"] = evaluation(
                    scores, model.classes_, labels, eligible, policy, cohort, negatives_test,
                )

    artifact = {
        **base, "camera_model": model, "camera_policy": camera_policy,
        "focused_source_videos": focused["source_videos"],
    }
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    joblib.dump(artifact, args.output, compress=3)
    print({key: report["camera_common"][key] for key in ("correct", "accepted", "words_correct", "unknown_accepted")})


if __name__ == "__main__":
    main()
