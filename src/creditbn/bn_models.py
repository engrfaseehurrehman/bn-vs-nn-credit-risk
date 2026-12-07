"""Bayesian-network classifiers built with pgmpy.

Four structures are supported:

* ``expert`` - a DAG designed by hand from domain knowledge (see EXPERT_EDGES);
* ``hc``     - a DAG learned from the training fold with Hill Climbing + BIC
               (local search in the space of DAGs, score = BIC);
* ``nb``     - naive Bayes (class -> every attribute), a classical reference point;
* ``tan``    - Tree-Augmented naive Bayes, a classifier-oriented learned structure.

``edges=`` can be passed to use any custom DAG (used by the ablation study).

Parameters (CPTs) are always estimated from the training fold with a BDeu
Dirichlet prior, which avoids zero probabilities for rare attribute values.

Prediction is *probabilistic inference*: the model returns P(rejected | evidence).

* With complete evidence the posterior only depends on the Markov blanket of
  the class; it is computed exactly and in vectorised form (``_posterior_complete``).
* With partial evidence (missing attributes, native or masked) the hidden variables are summed
  out with **Variable Elimination** (exact inference, pgmpy).
* The test-suite checks that both routes give identical results.
"""

from __future__ import annotations

import math
import time
import warnings

import networkx as nx
import numpy as np
import pandas as pd

from .config import POS_LABEL, TARGET
from .data import FEATURES, state_names

warnings.filterwarnings("ignore", category=FutureWarning, module="pgmpy")
warnings.filterwarnings("ignore", category=UserWarning, module="pgmpy")

import logging  # noqa: E402

logging.getLogger("pgmpy").setLevel(logging.ERROR)

from pgmpy.causal_discovery import HillClimbSearch  # noqa: E402
from pgmpy.inference import VariableElimination  # noqa: E402
from pgmpy.models import DiscreteBayesianNetwork  # noqa: E402
from pgmpy.parameter_estimator import DiscreteBayesianEstimator  # noqa: E402

# --------------------------------------------------------------------------
# Hand-designed structure (final design: "latent creditworthiness").
#
# Design rationale (layers):
#  * the bank's decision is modelled as the applicant's latent creditworthiness,
#    which shows itself in the observable attributes the bank looks at: the
#    credit history (does the applicant meet the bank's guidelines?), the area of
#    the property, marital status, education, the co-applicant's income and the
#    characteristics of the requested loan (amount and term);
#  * domain dependencies among attributes: a spouse is often the co-applicant
#    (married -> co-applicant income); married applicants have more dependents;
#    education and self-employment shape the applicant's income; income bounds
#    the amount that can be borrowed, and larger loans need longer terms;
#  * protected attribute: gender is placed as a *leaf* below marital status (the
#    two are strongly associated in the data), so it is outside the Markov
#    blanket of the decision: once marital status is known, gender cannot change
#    the prediction ("fairness by design").
# --------------------------------------------------------------------------
EXPERT_RISK_CHILDREN = [
    "credit_history", "property_area", "married", "education",
    "coapplicant_income", "loan_amount", "loan_term",
]
EXPERT_FEATURE_EDGES = [
    ("married", "gender"),
    ("married", "dependents"),
    ("married", "coapplicant_income"),
    ("education", "applicant_income"),
    ("self_employed", "applicant_income"),
    ("applicant_income", "loan_amount"),
    ("loan_amount", "loan_term"),
]
EXPERT_EDGES = [(TARGET, c) for c in EXPERT_RISK_CHILDREN] + EXPERT_FEATURE_EDGES

# First (discarded) design, kept for the ablation study: the decision is an
# *effect* of the applicant's profile (credit history, property area, marital
# status and education are its parents); loan characteristics are its effects.
EXPERT_EDGES_CAUSAL = [
    ("credit_history", TARGET), ("property_area", TARGET), ("married", TARGET),
    ("education", TARGET),
    (TARGET, "coapplicant_income"), (TARGET, "loan_amount"), (TARGET, "loan_term"),
] + EXPERT_FEATURE_EDGES


def tan_structure(data: pd.DataFrame, root: str | None = None) -> list[tuple[str, str]]:
    """Tree-Augmented Naive Bayes (Friedman, Geiger & Goldszmidt, 1997).

    1. weight every attribute pair by the class-conditional mutual information
       I(Xi ; Xj | class) estimated on the training data;
    2. build the maximum-weight spanning tree over the attributes;
    3. orient it away from a root attribute and add class -> every attribute.
    """
    feats = [c for c in data.columns if c != TARGET]
    n = len(data)
    codes = {c: pd.factorize(data[c])[0] for c in data.columns}  # NaN -> -1
    yk = codes[TARGET]
    g = nx.Graph()
    for i, a in enumerate(feats):
        for b in feats[i + 1:]:
            cmi = 0.0
            ok = (codes[a] >= 0) & (codes[b] >= 0)  # pairwise-complete rows
            for k in np.unique(yk):
                m = ok & (yk == k)
                pk = m.sum() / ok.sum()
                xa, xb = codes[a][m], codes[b][m]
                joint = pd.crosstab(xa, xb).to_numpy() / m.sum()
                pa, pb = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
                with np.errstate(divide="ignore", invalid="ignore"):
                    t = joint * np.log(joint / (pa * pb))
                cmi += pk * np.nansum(t)
            g.add_edge(a, b, weight=cmi)
    tree = nx.maximum_spanning_tree(g)
    root = root or feats[0]
    edges = list(nx.bfs_edges(tree, root))
    return [(TARGET, f) for f in feats] + edges


NODES = FEATURES + [TARGET]


def logit(p: np.ndarray | float, eps: float = 1e-12):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p) - np.log1p(-p)


class BNClassifier:
    """A discrete Bayesian network used as a probabilistic classifier."""

    def __init__(self, structure: str = "expert", ess: float = 5.0,
                 max_indegree: int | None = None,
                 edges: list[tuple[str, str]] | None = None):
        if structure not in {"expert", "hc", "nb", "tan", "custom"}:
            raise ValueError(structure)
        self.structure = structure
        self.custom_edges = edges
        self.ess = ess
        self.max_indegree = max_indegree
        self.states = state_names()
        self.model: DiscreteBayesianNetwork | None = None
        self.timings: dict[str, float] = {}

    # ------------------------------------------------------------------ fit
    def _learn_structure(self, data: pd.DataFrame) -> list[tuple[str, str]]:
        if self.structure == "custom":
            return list(self.custom_edges)
        if self.structure == "expert":
            return list(EXPERT_EDGES)
        if self.structure == "nb":
            return [(TARGET, f) for f in FEATURES]
        if self.structure == "tan":
            return tan_structure(data, root="credit_history")
        hc = HillClimbSearch(scoring_method="bic-d", max_indegree=self.max_indegree,
                             return_type="dag", show_progress=False)
        # pgmpy's score needs complete data: learn the structure on the complete
        # rows (the CPTs are then estimated from every row, see fit()).
        hc.fit(data.dropna())
        return list(hc.causal_graph_.edges())

    def fit(self, data: pd.DataFrame) -> "BNClassifier":
        """``data``: discrete training frame including the class column.

        Missing cells are allowed: each CPT is estimated from the rows in which
        the variable and its parents are observed (available-case counts).
        """
        data = data[NODES]
        t0 = time.perf_counter()
        edges = self._learn_structure(data)
        t1 = time.perf_counter()
        model = DiscreteBayesianNetwork()
        model.add_nodes_from(NODES)
        model.add_edges_from(edges)
        est = DiscreteBayesianEstimator(state_names=self.states, prior_type="BDeu",
                                        equivalent_sample_size=self.ess)
        model.fit(data, estimator=est)
        t2 = time.perf_counter()
        self.model = model
        self.timings = {"structure": t1 - t0, "parameters": t2 - t1, "total": t2 - t0}
        self._prepare_fast_inference()
        self._ve = VariableElimination(model)
        self._cache: dict[tuple, float] = {}
        return self

    @property
    def edges(self) -> list[tuple[str, str]]:
        return list(self.model.edges())

    def markov_blanket(self) -> list[str]:
        return sorted(self.model.get_markov_blanket(TARGET))

    def n_parameters(self) -> int:
        """Number of free parameters of the network (sum over CPTs)."""
        total = 0
        for cpd in self.model.get_cpds():
            card = cpd.cardinality
            total += (card[0] - 1) * int(np.prod(card[1:]))
        return total

    # ------------------------------------------------------- fast inference
    def _prepare_fast_inference(self) -> None:
        """Pre-compute log-CPTs of the factors that mention the class."""
        self._risk_states = self.states[TARGET]
        self._pos_idx = self._risk_states.index(POS_LABEL)
        factors = []
        for cpd in self.model.get_cpds():
            if TARGET in cpd.variables:
                logv = np.log(np.asarray(cpd.get_values()).reshape(cpd.cardinality))
                idx_maps = {v: {s: i for i, s in enumerate(cpd.state_names[v])}
                            for v in cpd.variables}
                factors.append((list(cpd.variables), logv, idx_maps))
        self._risk_factors = factors

    def _posterior_complete(self, X: pd.DataFrame) -> np.ndarray:
        """Exact P(rejected | x) for rows where every Markov-blanket variable is observed."""
        n = len(X)
        logp = np.zeros((n, len(self._risk_states)))
        for variables, logv, idx_maps in self._risk_factors:
            for r in range(len(self._risk_states)):
                index = []
                for v in variables:
                    if v == TARGET:
                        index.append(np.full(n, r))
                    else:
                        index.append(X[v].map(idx_maps[v]).to_numpy().astype(int))
                logp[:, r] += logv[tuple(index)]
        logp -= logp.max(axis=1, keepdims=True)
        p = np.exp(logp)
        p /= p.sum(axis=1, keepdims=True)
        return p[:, self._pos_idx]

    # -------------------------------------------------- variable elimination
    def _ve_cached(self, evidence_items: tuple) -> float:
        if evidence_items in self._cache:
            return self._cache[evidence_items]
        q = self._ve.query([TARGET], evidence=dict(evidence_items), show_progress=False)
        vals = dict(zip(q.state_names[TARGET], q.values))
        self._cache[evidence_items] = float(vals[POS_LABEL])
        return self._cache[evidence_items]

    def posterior_ve(self, evidence: dict) -> float:
        """P(rejected | evidence) by Variable Elimination (evidence may be partial)."""
        items = tuple(sorted((k, v) for k, v in evidence.items()
                             if k != TARGET and not (isinstance(v, float) and math.isnan(v))))
        return self._ve_cached(items)

    # ------------------------------------------------------------- predict
    def predict_proba(self, X: pd.DataFrame, force_ve: bool = False) -> np.ndarray:
        """P(rejected | observed attributes) for every row of a discrete frame.

        NaN cells are treated as *unobserved* and marginalised out.
        """
        X = X[[c for c in FEATURES if c in X.columns]]
        mb = [v for v in self.markov_blanket() if v in X.columns]
        if len(mb) < len(self.markov_blanket()):
            complete = np.zeros(len(X), dtype=bool)
        else:
            complete = X[mb].notna().all(axis=1).to_numpy()
        out = np.empty(len(X))
        if not force_ve and complete.any():
            out[complete] = self._posterior_complete(X.loc[complete])
        todo = np.where(~complete)[0] if not force_ve else np.arange(len(X))
        records = X.to_dict(orient="records")
        for i in todo:
            ev = {k: v for k, v in records[i].items()
                  if not (isinstance(v, float) and math.isnan(v)) and k in mb}
            # only the Markov blanket matters when it is fully observed; when it is
            # not, the rest of the evidence can matter too, so use everything.
            if len(ev) < len(mb):
                ev = {k: v for k, v in records[i].items()
                      if not (isinstance(v, float) and math.isnan(v))}
            out[i] = self.posterior_ve(ev)
        return out

    # ------------------------------------------------------- explanations
    def evidence_impact(self, row: dict) -> dict[str, float]:
        """Contribution of each observed attribute to the decision.

        impact(v) = logit P(rej | e) - logit P(rej | e without v)

        i.e. how much the log-odds of "rejected" change when the evidence on ``v`` is
        retracted (positive = this attribute pushes towards *rejection*). Computed with
        exact inference (Variable Elimination).
        """
        ev = {k: v for k, v in row.items() if k in FEATURES and isinstance(v, str)}
        base = logit(self.posterior_ve(ev))
        impact = {}
        for v in FEATURES:
            if v not in ev:
                continue
            reduced = {k: val for k, val in ev.items() if k != v}
            impact[v] = float(base - logit(self.posterior_ve(reduced)))
        return impact

    def mutual_information(self) -> dict[str, float]:
        """I(class ; X_v) in bits under the joint distribution of the model."""
        mi = {}
        for v in FEATURES:
            q = self._ve.query([TARGET, v], joint=True, show_progress=False)
            joint = q.values
            pr = joint.sum(axis=1 if q.variables[0] == TARGET else 0)
            pv = joint.sum(axis=0 if q.variables[0] == TARGET else 1)
            if q.variables[0] != TARGET:
                joint = joint.T
            with np.errstate(divide="ignore", invalid="ignore"):
                terms = joint * (np.log2(joint) - np.log2(pr[:, None]) - np.log2(pv[None, :]))
            mi[v] = float(np.nansum(terms))
        return mi

    def most_probable_explanation(self, variables: list[str], evidence: dict) -> dict:
        """MAP assignment of ``variables`` given ``evidence`` (exact, VE-based)."""
        return self._ve.map_query(variables=variables, evidence=evidence,
                                  show_progress=False)

    def graph(self) -> nx.DiGraph:
        g = nx.DiGraph()
        g.add_nodes_from(NODES)
        g.add_edges_from(self.edges)
        return g
