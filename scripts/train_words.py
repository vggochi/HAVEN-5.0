from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit, LeaveOneGroupOut

from app.services.libras_features import FEATURES_PER_FRAME, FRAMES_PER_SEQUENCE as FRAMES
from app.services.libras_model import DEFAULT_THRESHOLD, MIN_MARGIN as MARGIN, enough_word_motion
DISPLAY_LABELS = {"America": "América", "Maca": "Maçã"}


def make_model(algorithm):
    classifier = {"extra-trees": ExtraTreesClassifier, "random-forest": RandomForestClassifier}[algorithm]
    return classifier(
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


def choose_threshold(confidence, margins, correct, motion, minimum=0.0):
    """Choose the broadest coverage with 90% precision on calibration signers."""
    candidates = np.unique(np.append(confidence[confidence >= minimum], [minimum, DEFAULT_THRESHOLD]))
    candidates = candidates[candidates >= minimum]
    results = []
    for threshold in candidates:
        accepted = motion & (confidence >= threshold) & (margins >= MARGIN)
        count = int(accepted.sum())
        if count >= max(3, len(correct) // 10):
            results.append((float(correct[accepted].mean()), count, float(threshold)))
    reliable = [row for row in results if row[0] >= 0.90]
    if reliable:
        return max(reliable, key=lambda row: (row[1], row[0]))[2]
    raise SystemExit("A calibração não atingiu 90% de precisão entre as previsões aceitas. Modelo não gerado.")


def calibrate(X, y, groups, eligible, algorithm, minimum):
    scores = []
    vocabulary = set(y)
    for train, validation in LeaveOneGroupOut().split(X, y, groups):
        if set(y[train]) != vocabulary:
            continue
        classifier = make_model(algorithm).fit(X[train], y[train])
        scores.append((*score(classifier, X[validation], y[validation])[1:], eligible[validation]))
    if not scores:
        raise SystemExit("Sem folds de calibração com todas as classes no treino.")
    confidence, margins, correct, motion = (np.concatenate(values) for values in zip(*scores))
    return choose_threshold(confidence, margins, correct, motion, minimum)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="datasets/minds-libras/features.npz")
    parser.add_argument("--output", default="models/words.joblib")
    parser.add_argument("--allow-smaller-vocabulary", action="store_true")
    parser.add_argument("--report", type=Path, help="Salva métricas e matriz de confusão em JSON.")
    parser.add_argument("--algorithm", choices=["extra-trees", "random-forest"], default="extra-trees")
    parser.add_argument("--validation-signers", nargs="+")
    parser.add_argument("--test-signers", nargs="+")
    parser.add_argument("--minimum-confidence", type=float, default=0.0,
                        help="Piso de confiança escolhido com dados de calibração externos.")
    parser.add_argument("--dataset-reference", default=None, help="DOI ou URL da versão da base utilizada.")
    args = parser.parse_args()
    if not 0.0 <= args.minimum_confidence <= 1.0:
        parser.error("--minimum-confidence deve estar entre 0 e 1.")

    with np.load(args.features, allow_pickle=False) as data:
        X, y, groups = data["X"], data["y"].astype(str), data["groups"].astype(str)
        source_videos = [Path(name).name for name in data["paths"]] if "paths" in data else []
        feature_version = int(data["feature_version"]) if "feature_version" in data else 1
        eligible = data["eligible"].astype(bool) if feature_version == 2 else None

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

    if X.ndim != 2 or X.shape != (len(y), FRAMES * FEATURES_PER_FRAME) or not np.isfinite(X).all():
        raise SystemExit("As features não correspondem ao formato de sequência do HAVEN.")
    if len(groups) != len(y) or any(group.strip().lower() in {"", "unknown"} for group in groups):
        raise SystemExit("Todas as amostras precisam de um sinalizante identificado.")
    if len(set(y)) < 2 or len(X) < 10 or len(set(groups)) < 4:
        raise SystemExit("Use pelo menos duas classes, 10 vídeos e quatro sinalizantes identificados.")

    if len(source_videos) != len(set(source_videos)):
        raise SystemExit("Há vídeos duplicados nas features.")
    if feature_version not in {1, 2}:
        raise SystemExit("Versão de features desconhecida.")
    if eligible is None:
        eligible = np.array([enough_word_motion(v.reshape(FRAMES, FEATURES_PER_FRAME)) for v in X])
    if eligible.shape != (len(y),):
        raise SystemExit("A máscara de elegibilidade não corresponde às amostras.")
    validation = np.array([], dtype=int)
    if args.test_signers or args.validation_signers:
        test_signers = set(args.test_signers or [])
        validation_signers = set(args.validation_signers or [])
        if not test_signers or not validation_signers or test_signers & validation_signers:
            parser.error("Informe sinalizantes distintos para validação e teste.")
        if not (test_signers | validation_signers) <= set(groups):
            parser.error("Há sinalizantes de validação ou teste ausentes nas features.")
        test = np.flatnonzero(np.isin(groups, list(test_signers)))
        validation = np.flatnonzero(np.isin(groups, list(validation_signers)))
        train = np.flatnonzero(~np.isin(groups, list(test_signers | validation_signers)))
        if any(set(y[subset]) != set(y) for subset in (train, validation, test)):
            raise SystemExit("Todos os subconjuntos devem conter todas as classes.")
    else:
        train, test = split_for_evaluation(X, y, groups)

    evaluation_model = make_model(args.algorithm).fit(X[train], y[train])
    if len(validation):
        threshold = choose_threshold(*score(evaluation_model, X[validation], y[validation])[1:],
                                     eligible[validation], args.minimum_confidence)
    else:
        threshold = calibrate(X[train], y[train], groups[train], eligible[train],
                              args.algorithm, args.minimum_confidence)
    predictions, confidence, margins, correct = score(evaluation_model, X[test], y[test])
    accepted = eligible[test] & (confidence >= threshold) & (margins >= MARGIN)
    summary = {
        "holdout_accuracy": float(accuracy_score(y[test], predictions)),
        "holdout_samples": int(len(test)),
        "holdout_accepted": int(accepted.sum()),
        "holdout_correct_accepted": int((correct & accepted).sum()),
    }
    print("Sinalizantes de treino:", sorted(set(groups[train])))
    print("Sinalizantes de validação:", sorted(set(groups[validation])) or "Validação cruzada no treino")
    print("Sinalizantes de teste:", sorted(set(groups[test])))
    print("Limiar:", threshold)
    print(summary)
    print(classification_report(y[test], predictions, zero_division=0))

    if args.report:
        labels = sorted(set(y))
        labels_with_rejection = [*labels, "Não identificado"]
        filtered = np.where(accepted, predictions, labels_with_rejection[-1])
        report = {
            "train_signers": sorted(set(groups[train])),
            "validation_signers": sorted(set(groups[validation])),
            "test_signers": sorted(set(groups[test])),
            "feature_version": feature_version,
            "classifier": type(evaluation_model).__name__,
            "threshold": threshold,
            **summary,
            "labels": labels,
            "confusion_matrix": confusion_matrix(y[test], predictions, labels=labels).tolist(),
            "per_class": classification_report(y[test], predictions, labels=labels, output_dict=True, zero_division=0),
            "labels_with_rejection": labels_with_rejection,
            "confusion_matrix_with_rejection": confusion_matrix(y[test], filtered, labels=labels_with_rejection).tolist(),
            "per_class_with_rejection": classification_report(y[test], filtered, labels=labels_with_rejection,
                                                              output_dict=True, zero_division=0),
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".tmp")
    joblib.dump({
        "model": evaluation_model,
        "classes": list(evaluation_model.classes_),
        "mode": "words",
        "frames": FRAMES,
        "feature_version": feature_version,
        "dataset": "MINDS-Libras",
        "dataset_reference": args.dataset_reference,
        "threshold": threshold,
        "test_signers": sorted(set(groups[test])),
        "validation_signers": sorted(set(groups[validation])),
        "samples": int(len(train)),
        "source_videos": [source_videos[i] for i in train] if source_videos else [],
        "signers": sorted(set(groups[train])),
        **summary,
    }, temp, compress=3)
    temp.replace(output)
    print(f"Modelo salvo em: {output}")


if __name__ == "__main__":
    main()
