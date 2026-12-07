"""Sub-symbolic models: a small neural network and a logistic-regression baseline.

The neural network is ``SimpleMLP`` (simple_mlp.py), written from scratch in NumPy:
one hidden layer of ReLU neurons and a sigmoid output, trained by gradient descent
with back-propagation, weight decay and early stopping.

Both models are scikit-learn pipelines (preprocessing inside the pipeline, so scaling and
one-hot statistics are learned on the training fold only). Hyper-parameters are
chosen by an *inner* stratified cross-validation on the training fold, optimising
log-loss: a proper scoring rule, so the selected model also yields good
probabilities for the cost-sensitive decision.
"""

from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from .data import FEATURES, make_numeric_preprocessor
from .simple_mlp import SimpleMLP

warnings.filterwarnings("ignore", category=ConvergenceWarning)

MLP_GRID = {
    "clf__n_hidden": [4, 8, 16],                 # neurons in the hidden layer
    "clf__l2": [1e-3, 1e-2, 1e-1, 1.0],          # weight decay
}
# smaller grid used when many models must be trained (data-efficiency study)
MLP_GRID_SMALL = {
    "clf__n_hidden": [8],
    "clf__l2": [1e-2, 1e-1, 1.0],
}
LR_GRID = {"clf__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]}


def make_mlp(seed: int = 0) -> Pipeline:
    mlp = SimpleMLP(n_hidden=8, l2=0.01, learning_rate=0.1, max_epochs=3000,
                    patience=200, val_fraction=0.15, random_state=seed)
    return Pipeline([("prep", make_numeric_preprocessor()), ("clf", mlp)])


def make_lr(seed: int = 0) -> Pipeline:
    lr = LogisticRegression(C=1.0, max_iter=5000, random_state=seed)
    return Pipeline([("prep", make_numeric_preprocessor()), ("clf", lr)])


class TunedModel:
    """Grid search (inner CV, log-loss) + refit on the whole training fold."""

    def __init__(self, kind: str = "mlp", grid: dict | None = None, inner_folds: int = 3,
                 seed: int = 0):
        self.kind = kind
        self.seed = seed
        self.inner_folds = inner_folds
        if grid is None:
            grid = MLP_GRID if kind == "mlp" else LR_GRID
        self.grid = grid
        self.best_params_: dict | None = None
        self.timings: dict[str, float] = {}

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "TunedModel":
        base = make_mlp(self.seed) if self.kind == "mlp" else make_lr(self.seed)
        n_min = np.bincount(y).min()
        folds = max(2, min(self.inner_folds, n_min))
        cv = StratifiedKFold(folds, shuffle=True, random_state=self.seed)
        t0 = time.perf_counter()
        search = GridSearchCV(base, self.grid, scoring="neg_log_loss", cv=cv, n_jobs=-1,
                              refit=False)
        search.fit(X[FEATURES], y)
        t1 = time.perf_counter()
        self.best_params_ = search.best_params_
        self.pipeline = base.set_params(**self.best_params_)
        self.pipeline.fit(X[FEATURES], y)
        t2 = time.perf_counter()
        self.timings = {"tuning": t1 - t0, "final_fit": t2 - t1, "total": t2 - t0}
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(X[FEATURES])[:, 1]
