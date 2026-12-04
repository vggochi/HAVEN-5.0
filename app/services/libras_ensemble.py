"""A probability blend for classifiers with the same word features and vocabulary."""
from __future__ import annotations

import numpy as np


class WordEnsemble:
    def __init__(self, models, weights):
        self.models = tuple(models)
        self.weights = tuple(weights)
        self.classes_ = self.models[0].classes_
        self.n_features_in_ = self.models[0].n_features_in_
        if len(self.models) != len(self.weights) or any(
            not np.array_equal(model.classes_, self.classes_) or model.n_features_in_ != self.n_features_in_
            for model in self.models
        ):
            raise ValueError("Os classificadores precisam compartilhar o formato e o vocabulário.")

    def predict_proba(self, features):
        scores = [model.predict_proba(features) for model in self.models]
        return np.average(scores, axis=0, weights=self.weights)
