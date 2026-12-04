from __future__ import annotations

import argparse
import sys
import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from app.services.libras_features import frame_to_vector, sequence_to_vector, FRAMES_PER_SEQUENCE


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="datasets/letters/letters-export.json")
    parser.add_argument("--output", default="models/letters.joblib")
    parser.add_argument("--static-only", action="store_true", help="Treina o modelo legado sem J/Z.")
    args = parser.parse_args()

    source = Path(args.input)
    if not source.exists():
        raise SystemExit(f"Não encontrei {source}. Exporte as amostras do coletor administrativo.")

    dataset = json.loads(source.read_text(encoding="utf-8"))
    samples = dataset.get("samples", [])
    X, y, groups = [], [], []

    for sample in samples:
        label = str(sample.get("label", "")).strip().upper()
        frames = sample.get("frames", [])
        vectors = []
        for frame in frames:
            vector = frame_to_vector(frame.get("hands", []))
            if np.any(np.abs(vector) > 1e-8):
                vectors.append(vector)
        if label not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" or len(label) != 1 or len(vectors) < 4:
            continue
        if args.static_only and label in {"J", "Z"}:
            continue
        # Uma amostra gravada vira um único vetor médio; frames não são tratados como amostras independentes.
        if args.static_only:
            X.append(vectors[len(vectors)//2])
        else:
            visible = [i for i, f in enumerate(frames) if f.get("hands")]
            if len(visible) < 8:
                continue
            X.append(sequence_to_vector(frames[visible[0]:visible[-1]+1]))
        y.append(label)
        groups.append(str(sample.get("contributor_code") or "sem-identificacao"))

    if len(X) < 20 or len(set(y)) < 2:
        raise SystemExit("Poucas amostras válidas. Grave mais exemplos de várias letras.")

    X, y, groups = np.stack(X), np.array(y), np.array(groups)
    if "sem-identificacao" in groups or len(set(groups)) < 3:
        raise SystemExit("Informe códigos anônimos de pelo menos 3 participantes e grave todas as classes para cada um.")
    split = next(((tr,te) for tr,te in GroupShuffleSplit(n_splits=100,test_size=0.25,random_state=42).split(X,y,groups) if set(y[tr]) == set(y) and set(y[te]) == set(y)), None)
    if split is None:
        raise SystemExit("Não foi possível separar participantes mantendo todas as letras no treino e teste.")
    train_idx, test_idx = split

    evaluation_model = RandomForestClassifier(
        n_estimators=400, class_weight="balanced", random_state=42, n_jobs=-1
    )
    evaluation_model.fit(X[train_idx], y[train_idx])
    pred = evaluation_model.predict(X[test_idx])

    print("\n=== AVALIAÇÃO HOLDOUT ===")
    print("Acurácia:", round(accuracy_score(y[test_idx], pred), 4))
    print(classification_report(y[test_idx], pred, zero_division=0))

    final_model = RandomForestClassifier(
        n_estimators=400, class_weight="balanced", random_state=42, n_jobs=-1
    )
    final_model.fit(X, y)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": final_model,
        "classes": list(final_model.classes_),
        "mode": "letters",
        "feature_version": 1,
        "sequence_model": not args.static_only,
        "frames": FRAMES_PER_SEQUENCE,
        "samples": int(len(y)),
        "signers": sorted(set(groups)),
    }, output)
    print(f"Modelo salvo em: {output}")
    print("Classes treinadas:", ", ".join(final_model.classes_))
    missing = sorted({"J", "Z"} - set(final_model.classes_))
    if missing:
        print("Letras dinâmicas não treinadas:", ", ".join(missing))


if __name__ == "__main__":
    main()
