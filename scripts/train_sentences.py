"""Train a closed-vocabulary Libras sentence classifier on real, consented clips.

Input JSON: {"samples":[{"translation":"Portuguese sentence","contributor_code":"anonymous-id","frames":[{"hands":[...]}]}]}
This is not open-vocabulary or fluent translation.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
from app.services.libras_features import multimodal_sequence, multimodal_usable

N_FRAMES = 64


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="datasets/sentences/sentences-export.json")
    parser.add_argument("--output", default="candidate-models/sentences.joblib")
    parser.add_argument("--report", default="reports/sentences-evaluation.json")
    args = parser.parse_args()
    source = Path(args.input)
    if not source.is_file():
        raise SystemExit("Colete gravações reais de frases em Libras antes de treinar.")
    samples = json.loads(source.read_text(encoding="utf-8"))["samples"]
    X, y, groups = [], [], []
    for sample in samples:
        label = str(sample.get("translation", "")).strip()
        signer = str(sample.get("contributor_code") or "").strip()
        frames = sample.get("frames") or []
        visible = [i for i,f in enumerate(frames) if f.get("hands")]
        if not label or not signer or not multimodal_usable(frames):
            continue
        X.append(multimodal_sequence(frames, N_FRAMES).ravel())
        y.append(label)
        groups.append(signer)
    if len(set(y)) < 2 or len(set(groups)) < 4:
        raise SystemExit("São necessárias pelo menos duas frases e quatro sinalizantes.")
    X, y, groups = np.stack(X), np.array(y), np.array(groups)
    counts = {label: int(np.sum(y == label)) for label in sorted(set(y))}
    if min(counts.values()) < 20:
        raise SystemExit(f"São necessárias pelo menos 20 amostras por frase: {counts}")
    labels = sorted(counts)
    split = next(((tr,te) for tr,te in GroupShuffleSplit(n_splits=100,test_size=.25,random_state=42).split(X,y,groups)
                  if set(y[tr]) == set(y[te]) == set(labels)), None)
    if split is None:
        raise SystemExit("Todas as frases precisam aparecer no treino e no teste, com sinalizantes distintos.")
    tr, te = split
    def classifier():
        return RandomForestClassifier(n_estimators=400,class_weight="balanced",random_state=42,n_jobs=-1)
    evaluation = classifier().fit(X[tr],y[tr])
    predictions = evaluation.predict(X[te])
    probs = evaluation.predict_proba(X[te])
    ordered = np.sort(probs,axis=1)
    accepted = (ordered[:,-1]>=.75)&((ordered[:,-1]-ordered[:,-2])>=.15)
    report = {"accuracy":float(accuracy_score(y[te],predictions)),
              "coverage":float(np.mean(accepted)),
              "accepted_accuracy":float(np.mean(predictions[accepted]==y[te][accepted])) if np.any(accepted) else None,
              "classification_report":classification_report(y[te],predictions,output_dict=True,zero_division=0),
              "labels":labels,"confusion_matrix":confusion_matrix(y[te],predictions,labels=labels).tolist(),
              "counts":counts,"test_signers":sorted(set(groups[te])),
              "limitation":"Closed vocabulary; hands, face and pose; no open-vocabulary fluent translation."}
    report_path=Path(args.report)
    report_path.parent.mkdir(parents=True,exist_ok=True)
    report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    model=classifier().fit(X,y)
    output=Path(args.output)
    output.parent.mkdir(parents=True,exist_ok=True)
    joblib.dump({"model":model,"mode":"sentences","frames":N_FRAMES,"feature_version":2,"classes":list(model.classes_)},output)
    print(json.dumps(report,ensure_ascii=False))
    print("Modelo candidato salvo; valide com pessoas e frases desconhecidas antes de publicar.")

if __name__ == "__main__":
    main()
