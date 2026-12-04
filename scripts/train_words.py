from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, f1_score
import json
from sklearn.model_selection import GroupShuffleSplit, train_test_split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="datasets/minds-libras/features.npz")
    parser.add_argument("--output", default="models/words.joblib")
    parser.add_argument("--min-per-class", type=int, default=12)
    parser.add_argument("--report", default="reports/words-evaluation.json")
    args = parser.parse_args()

    data = np.load(args.features, allow_pickle=False)
    X, y, groups = data["X"], data["y"].astype(str), data["groups"].astype(str)

    if len(set(y)) < 2 or len(X) < 10:
        raise SystemExit("Poucos dados: são necessárias pelo menos duas classes e 10 vídeos.")

    labels = set(y)
    counts = {label: int(np.sum(y == label)) for label in sorted(labels)}
    if min(counts.values()) < args.min_per_class:
        raise SystemExit(f"Amostras insuficientes por classe: {counts}")
    if len(set(groups)) < 3:
        raise SystemExit("São necessários pelo menos 3 sinalizantes identificados para uma avaliação por pessoa.")
    splitter = GroupShuffleSplit(n_splits=100, test_size=0.25, random_state=42)
    split = next(((tr, te) for tr, te in splitter.split(X, y, groups)
                  if set(y[tr]) == labels and set(y[te]) == labels), None)
    if split is None:
        raise SystemExit("Não há divisão por sinalizante com todas as classes em treino e teste. Adicione vídeos balanceados.")
    train_idx, test_idx = split
    print("Sinalizantes de treino:", sorted(set(groups[train_idx])))
    print("Sinalizantes de teste:", sorted(set(groups[test_idx])))

    evaluation_model = RandomForestClassifier(
        n_estimators=500,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    evaluation_model.fit(X[train_idx], y[train_idx])
    predictions = evaluation_model.predict(X[test_idx])

    print("\n=== AVALIAÇÃO HOLDOUT ===")
    print("Acurácia:", round(accuracy_score(y[test_idx], predictions), 4))
    print(classification_report(y[test_idx], predictions, zero_division=0))

    report = {"samples": len(y), "counts": counts, "accuracy": float(accuracy_score(y[test_idx], predictions)),
              "macro_f1": float(f1_score(y[test_idx], predictions, average="macro", zero_division=0)),
              "labels": sorted(labels), "confusion_matrix": confusion_matrix(y[test_idx], predictions, labels=sorted(labels)).tolist(),
              "per_class": classification_report(y[test_idx], predictions, output_dict=True, zero_division=0),
              "test_signers": sorted(set(groups[test_idx]))}
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    final_model = RandomForestClassifier(
        n_estimators=500,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    final_model.fit(X, y)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".tmp")
    joblib.dump({
        "model": final_model,
        "classes": list(final_model.classes_),
        "mode": "words",
        "frames": 32,
        "feature_version": 1,
        "dataset": "MINDS-Libras",
        "holdout_accuracy": float(accuracy_score(y[test_idx], predictions)),
        "test_signers": sorted(set(groups[test_idx])),
        "samples": int(len(y)),
        "signers": sorted(set(groups)),
    }, temp)
    temp.replace(output)
    print(f"Modelo salvo em: {output}")
    print("IMPORTANTE: a avaliação acima é uma estimativa do conjunto separado, não uma garantia de desempenho real.")


if __name__ == "__main__":
    main()
