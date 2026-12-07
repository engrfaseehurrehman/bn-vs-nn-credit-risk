"""A small neural network written from scratch with NumPy (no deep-learning library).

Architecture (one hidden layer, "multilayer perceptron"):

    input x (21 numbers)  --W1,b1-->  hidden h (H neurons, ReLU)  --w2,b2-->  output p

    z1 = x @ W1 + b1          weighted sums of the inputs, one per hidden neuron
    h  = relu(z1)             each hidden neuron keeps its sum if positive, else 0
    z2 = h @ w2 + b2          weighted sum of the hidden neurons (a single number)
    p  = sigmoid(z2)          squashed into (0, 1): the probability that the loan is rejected

Training = find W1, b1, w2, b2 that make p close to the true label y (1 = rejected).

    loss = mean over applicants of  -[ y*log(p) + (1-y)*log(1-p) ]     (cross-entropy)
           + l2/2 * (sum of squared weights)                            (weight decay)

Gradient descent repeats three steps for many epochs:
    1. forward pass:  compute p for every training applicant;
    2. backward pass: compute how the loss changes with every weight (back-propagation,
       i.e. the chain rule applied layer by layer, from the output back to the input);
    3. update:        move every weight a small step against its gradient,
                      W <- W - learning_rate * dLoss/dW.

To avoid over-fitting a few hundred examples we use (a) weight decay (the l2 term) and
(b) early stopping: 15% of the training data is held out, and we keep the weights that
gave the lowest loss on it, stopping when it has not improved for ``patience`` epochs.

The class follows the scikit-learn interface (fit / predict_proba), so it can be put in a
Pipeline and tuned with GridSearchCV exactly like any other model.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(z, 0.0)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class SimpleMLP(BaseEstimator, ClassifierMixin):
    """One-hidden-layer neural network trained by full-batch gradient descent.

    Parameters
    ----------
    n_hidden : number of hidden neurons H.
    l2 : weight-decay strength (penalty on large weights).
    learning_rate : step size of gradient descent.
    max_epochs : maximum number of passes over the training data.
    patience : early stopping - stop after this many epochs without improvement
        of the validation loss.
    val_fraction : share of the training data held out for early stopping.
    random_state : seed for the weight initialisation and the validation split.
    """

    def __init__(self, n_hidden: int = 8, l2: float = 0.01, learning_rate: float = 0.1,
                 max_epochs: int = 3000, patience: int = 200, val_fraction: float = 0.15,
                 random_state: int = 0):
        self.n_hidden = n_hidden
        self.l2 = l2
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_fraction = val_fraction
        self.random_state = random_state

    # ------------------------------------------------------------------ forward
    def _forward(self, X: np.ndarray, params: dict):
        """Return the probability p and the intermediate values needed by backprop."""
        z1 = X @ params["W1"] + params["b1"]        # (n, H)
        h = relu(z1)                                 # (n, H)
        z2 = h @ params["w2"] + params["b2"]         # (n,)
        p = sigmoid(z2)                              # (n,)
        return p, (z1, h)

    def _loss(self, X: np.ndarray, y: np.ndarray, params: dict) -> float:
        p, _ = self._forward(X, params)
        p = np.clip(p, 1e-12, 1 - 1e-12)
        ce = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        penalty = 0.5 * self.l2 * (np.sum(params["W1"] ** 2) + np.sum(params["w2"] ** 2))
        return float(ce + penalty)

    # ----------------------------------------------------------------- backward
    def _gradients(self, X: np.ndarray, y: np.ndarray, params: dict) -> dict:
        """Back-propagation: the derivative of the loss with respect to every weight."""
        n = len(y)
        p, (z1, h) = self._forward(X, params)
        # output layer: for sigmoid + cross-entropy the derivative w.r.t. z2 is simply p - y
        d_z2 = (p - y) / n                              # (n,)
        g_w2 = h.T @ d_z2 + self.l2 * params["w2"]      # (H,)
        g_b2 = d_z2.sum()
        # hidden layer: send the error back through w2, then through the ReLU
        # (the ReLU passes the gradient only where its input was positive)
        d_h = np.outer(d_z2, params["w2"])              # (n, H)
        d_z1 = d_h * (z1 > 0)                           # (n, H)
        g_W1 = X.T @ d_z1 + self.l2 * params["W1"]      # (d, H)
        g_b1 = d_z1.sum(axis=0)                         # (H,)
        return {"W1": g_W1, "b1": g_b1, "w2": g_w2, "b2": g_b2}

    # --------------------------------------------------------------------- fit
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.classes_ = np.array([0, 1])
        rng = np.random.default_rng(self.random_state)

        # hold out a stratified validation set for early stopping
        val = np.zeros(len(y), dtype=bool)
        for c in (0, 1):
            idx = np.where(y == c)[0]
            k = max(1, int(round(self.val_fraction * len(idx))))
            val[rng.choice(idx, size=min(k, len(idx) - 1), replace=False)] = True
        Xtr, ytr, Xva, yva = X[~val], y[~val], X[val], y[val]

        # random initialisation (He initialisation, suited to ReLU units)
        d, H = X.shape[1], self.n_hidden
        params = {"W1": rng.normal(0, np.sqrt(2 / d), size=(d, H)), "b1": np.zeros(H),
                  "w2": rng.normal(0, np.sqrt(1 / H), size=H), "b2": 0.0}

        best = (np.inf, {k: np.copy(v) for k, v in params.items()}, 0)
        self.history_ = []                     # (train loss, validation loss) per epoch
        for epoch in range(self.max_epochs):
            grads = self._gradients(Xtr, ytr, params)           # 1-2. forward + backward
            for k in params:                                     # 3. gradient-descent step
                params[k] = params[k] - self.learning_rate * grads[k]
            val_loss = self._loss(Xva, yva, params)
            self.history_.append((self._loss(Xtr, ytr, params), val_loss))
            if val_loss < best[0] - 1e-6:
                best = (val_loss, {k: np.copy(v) for k, v in params.items()}, epoch)
            elif epoch - best[2] >= self.patience:               # early stopping
                break

        self.params_ = best[1]
        self.best_epoch_ = best[2]
        self.n_epochs_ = len(self.history_)
        # attributes in the same format as scikit-learn's MLP (used to count parameters)
        self.coefs_ = [self.params_["W1"], self.params_["w2"][:, None]]
        self.intercepts_ = [self.params_["b1"], np.atleast_1d(self.params_["b2"])]
        return self

    # ----------------------------------------------------------------- predict
    def predict_proba(self, X) -> np.ndarray:
        p, _ = self._forward(np.asarray(X, dtype=float), self.params_)
        return np.column_stack([1 - p, p])

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
