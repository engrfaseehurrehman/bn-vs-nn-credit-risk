"""Correctness checks for the core components.  Run with:  python -m pytest -q"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from creditbn.bn_models import BNClassifier, tan_structure  # noqa: E402
from creditbn.config import COST_THRESHOLD  # noqa: E402
from creditbn.data import FEATURES, discretize, load_raw, state_names  # noqa: E402
from creditbn.metrics import evaluate, misclassification_cost  # noqa: E402
from creditbn.sampling import CompiledBN  # noqa: E402


@pytest.fixture(scope="module")
def data():
    X, y = load_raw()
    return X, y, discretize(X, y)


def test_dataset_shape(data):
    X, y, D = data
    assert X.shape == (614, 11)
    assert y.sum() == 192                      # 192 rejected, 422 approved
    # discretisation covers every observed value; only native gaps stay missing
    assert (D[FEATURES].isna().to_numpy() == X[FEATURES].isna().to_numpy()).all()
    assert X.isna().any(axis=1).sum() == 134   # applications with a missing attribute
    names = state_names()
    for c in FEATURES:
        assert set(D[c].dropna().unique()) <= set(names[c])


def test_cost_threshold_is_bayes_optimal():
    assert COST_THRESHOLD == pytest.approx(1 / 6)
    y = np.array([1, 0, 1, 0])
    assert misclassification_cost(y, np.array([0, 0, 1, 1])) == pytest.approx((5 + 1) / 4)


@pytest.mark.parametrize("structure", ["expert", "nb", "tan", "hc"])
def test_fast_posterior_equals_variable_elimination(data, structure):
    """The vectorised Markov-blanket posterior must equal exact VE."""
    X, y, D = data
    bn = BNClassifier(structure).fit(D.iloc[:500])
    test = D.iloc[500:].dropna()[FEATURES].iloc[:60]   # complete rows -> fast path
    fast = bn.predict_proba(test)
    ve = bn.predict_proba(test, force_ve=True)
    np.testing.assert_allclose(fast, ve, atol=1e-10)


def test_missing_values_are_marginalised(data):
    """With an attribute hidden, the BN prediction equals the VE posterior."""
    X, y, D = data
    bn = BNClassifier("expert").fit(D)
    row = D.iloc[[3]][FEATURES].copy()
    row["credit_history"] = np.nan
    p = bn.predict_proba(row)[0]
    ev = {k: v for k, v in row.iloc[0].items() if isinstance(v, str)}
    assert p == pytest.approx(bn.posterior_ve(ev))
    # no evidence at all -> the prior
    assert bn.posterior_ve({}) == pytest.approx((D.status == "rejected").mean(), abs=0.02)


def test_samplers_converge_to_exact(data):
    X, y, D = data
    bn = BNClassifier("expert").fit(D)
    cb = CompiledBN(bn.model)
    rng = np.random.default_rng(0)
    ev = {k: D.iloc[1][k] for k in ["credit_history", "property_area", "married"]}
    exact = bn.posterior_ve(ev)
    rs, acc = cb.rejection_sampling(ev, 50_000, rng)
    lw, _ = cb.likelihood_weighting(ev, 50_000, rng)
    gb = cb.gibbs_sampling(ev, 20_000, rng)
    assert acc > 0
    for est in (rs, lw, gb):
        assert est == pytest.approx(exact, abs=0.02)


def test_tan_is_a_tree_plus_class(data):
    X, y, D = data
    edges = tan_structure(D, root="credit_history")
    feat_edges = [e for e in edges if "status" not in e]
    assert len(feat_edges) == len(FEATURES) - 1          # spanning tree
    assert sum(1 for e in edges if e[0] == "status") == len(FEATURES)


def test_gender_outside_markov_blanket(data):
    """Fairness by design: with marital status known, gender cannot move the decision."""
    X, y, D = data
    bn = BNClassifier("expert").fit(D)
    assert "gender" not in bn.markov_blanket()
    assert bn.posterior_ve({"married": "yes", "gender": "male"}) == pytest.approx(
        bn.posterior_ve({"married": "yes", "gender": "female"}))


def test_native_missing_rows_are_predicted(data):
    """Rows with native gaps go through Variable Elimination and give valid posteriors."""
    X, y, D = data
    bn = BNClassifier("hc").fit(D)
    p = bn.predict_proba(D[D[FEATURES].isna().any(axis=1)][FEATURES])
    assert np.isfinite(p).all() and ((p > 0) & (p < 1)).all()


def test_metrics_perfect_classifier():
    y = np.array([0, 0, 1, 1])
    m = evaluate(y, np.array([0.01, 0.02, 0.98, 0.99]))
    assert m["auc"] == 1 and m["cost"] == 0 and m["accuracy"] == 1


def test_simple_mlp_gradients_match_numerical_derivatives():
    """Back-propagation must agree with finite differences (the classic gradient check)."""
    from creditbn.simple_mlp import SimpleMLP
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 5))
    y = (rng.random(30) < 0.4).astype(float)
    net = SimpleMLP(n_hidden=4, l2=0.1)
    params = {"W1": rng.normal(size=(5, 4)), "b1": rng.normal(size=4),
              "w2": rng.normal(size=4), "b2": 0.3}
    grads = net._gradients(X, y, params)
    eps = 1e-6
    for name in ["W1", "b1", "w2"]:
        for idx in np.ndindex(params[name].shape):
            plus = {k: np.copy(v) for k, v in params.items()}
            minus = {k: np.copy(v) for k, v in params.items()}
            plus[name][idx] += eps
            minus[name][idx] -= eps
            num = (net._loss(X, y, plus) - net._loss(X, y, minus)) / (2 * eps)
            assert grads[name][idx] == pytest.approx(num, abs=1e-6)


def test_simple_mlp_learns_a_nonlinear_rule():
    """One hidden layer can learn XOR-like data, which a linear model cannot."""
    from creditbn.simple_mlp import SimpleMLP
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(1)
    X = rng.uniform(-1, 1, size=(400, 2))
    y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)
    net = SimpleMLP(n_hidden=8, l2=1e-4, learning_rate=0.5, random_state=0).fit(X, y)
    assert roc_auc_score(y, net.predict_proba(X)[:, 1]) > 0.95
