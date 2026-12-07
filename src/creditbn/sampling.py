"""Approximate inference by sampling, implemented from scratch (vectorised NumPy).

Implements the three classical stochastic-simulation algorithms for Bayesian
networks (Russell & Norvig, AIMA 4th ed., Sec. 13.4):

* rejection sampling      - prior samples, discard those inconsistent with e;
* likelihood weighting    - fix the evidence, weight each sample by P(e | parents);
* Gibbs sampling (MCMC)   - resample each hidden variable from P(X | mb(X)).

They are compared against exact Variable Elimination in ``experiments``.
"""

from __future__ import annotations

import networkx as nx
import numpy as np

from .config import POS_LABEL, TARGET


class CompiledBN:
    """Array view of a fitted pgmpy network, for fast vectorised sampling."""

    def __init__(self, model):
        self.order = list(nx.topological_sort(nx.DiGraph(model.edges())))
        for n in model.nodes():
            if n not in self.order:
                self.order.insert(0, n)
        self.states = {}
        self.cpt = {}      # var -> array (card_var, card_p1, card_p2, ...)
        self.parents = {}
        for cpd in model.get_cpds():
            v = cpd.variable
            self.states[v] = list(cpd.state_names[v])
            self.parents[v] = list(cpd.variables[1:])
            self.cpt[v] = np.asarray(cpd.get_values()).reshape(cpd.cardinality)
        self.children = {v: [c for c in self.order if v in self.parents[c]]
                         for v in self.order}
        self.card = {v: len(self.states[v]) for v in self.order}

    # ----------------------------------------------------------- helpers
    def encode(self, evidence: dict) -> dict[str, int]:
        return {k: self.states[k].index(v) for k, v in evidence.items()}

    def _cond(self, v: str, assign: dict[str, np.ndarray]) -> np.ndarray:
        """P(v | parents) for every sample: array (n, card_v)."""
        idx = tuple(assign[p] for p in self.parents[v])
        table = self.cpt[v]
        if not idx:
            n = len(next(iter(assign.values()))) if assign else 1
            return np.broadcast_to(table, (n, table.shape[0]))
        return np.moveaxis(table[(slice(None),) + idx], 0, -1)

    @staticmethod
    def _draw(probs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        cdf = np.cumsum(probs, axis=1)
        u = rng.random((probs.shape[0], 1)) * cdf[:, -1:]
        return (u > cdf).sum(axis=1)

    # --------------------------------------------------- the algorithms
    def rejection_sampling(self, evidence: dict, n: int, rng) -> tuple[float, int]:
        """Returns (estimate of P(bad | e), number of accepted samples)."""
        e = self.encode(evidence)
        assign: dict[str, np.ndarray] = {}
        for v in self.order:  # prior sampling in topological order
            probs = (self._cond(v, assign) if self.parents[v]
                     else np.broadcast_to(self.cpt[v], (n, self.card[v])))
            assign[v] = self._draw(probs, rng)
        keep = np.ones(n, dtype=bool)
        for k, val in e.items():
            keep &= assign[k] == val
        pos = self.states[TARGET].index(POS_LABEL)
        acc = int(keep.sum())
        if acc == 0:
            return float("nan"), 0
        return float(np.mean(assign[TARGET][keep] == pos)), acc

    def likelihood_weighting(self, evidence: dict, n: int, rng) -> tuple[float, float]:
        """Returns (estimate of P(bad | e), effective sample size)."""
        e = self.encode(evidence)
        assign: dict[str, np.ndarray] = {}
        logw = np.zeros(n)
        for v in self.order:
            probs = (self._cond(v, assign) if self.parents[v]
                     else np.broadcast_to(self.cpt[v], (n, self.card[v])))
            if v in e:
                assign[v] = np.full(n, e[v])
                logw += np.log(probs[:, e[v]])
            else:
                assign[v] = self._draw(probs, rng)
        w = np.exp(logw - logw.max())
        pos = self.states[TARGET].index(POS_LABEL)
        est = float(np.sum(w * (assign[TARGET] == pos)) / w.sum())
        ess = float(w.sum() ** 2 / np.sum(w ** 2))
        return est, ess

    def gibbs_sampling(self, evidence: dict, n: int, rng, n_chains: int = 20,
                       burn_in: int = 50) -> float:
        """Returns the estimate of P(bad | e) from ``n`` post-burn-in samples.

        ``n_chains`` independent chains are run in parallel; each sweep resamples
        every non-evidence variable from its Markov-blanket conditional.
        """
        e = self.encode(evidence)
        hidden = [v for v in self.order if v not in e]
        # initialise with a likelihood-weighting style forward pass
        assign: dict[str, np.ndarray] = {}
        for v in self.order:
            if v in e:
                assign[v] = np.full(n_chains, e[v])
            else:
                probs = (self._cond(v, assign) if self.parents[v]
                         else np.broadcast_to(self.cpt[v], (n_chains, self.card[v])))
                assign[v] = self._draw(probs, rng)
        pos = self.states[TARGET].index(POS_LABEL)
        sweeps = burn_in + int(np.ceil(n / n_chains))
        hits, count = 0, 0
        for s in range(sweeps):
            for v in hidden:
                logp = np.zeros((n_chains, self.card[v]))
                for val in range(self.card[v]):
                    a = dict(assign)
                    a[v] = np.full(n_chains, val)
                    logp[:, val] += np.log(self._cond(v, a)[:, val] if self.parents[v]
                                           else self.cpt[v][val])
                    for c in self.children[v]:
                        logp[:, val] += np.log(self._cond(c, a)[np.arange(n_chains),
                                                                a[c]])
                p = np.exp(logp - logp.max(axis=1, keepdims=True))
                p /= p.sum(axis=1, keepdims=True)
                assign[v] = self._draw(p, rng)
            if s >= burn_in:
                hits += int(np.sum(assign[TARGET] == pos))
                count += n_chains
        return hits / count
