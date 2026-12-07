"""All experiments of the study. Each function saves its raw results in results/.

* ``run_performance``     - RQ1: accuracy, F1, AUC, cost, calibration, timings
                            (repeated stratified k-fold CV, identical splits for all models)
* ``run_data_efficiency`` - RQ3a: training on 10/25/50/100 % of each training fold
* ``run_missing``         - RQ3b: attributes hidden at prediction time
* ``run_inference``       - exact (VE) vs approximate (sampling) inference
* ``run_interpretability``- RQ2: global + local explanations and their agreement
"""

from __future__ import annotations

import json
import time
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, train_test_split

from .bn_models import (EXPERT_EDGES, EXPERT_EDGES_CAUSAL, EXPERT_RISK_CHILDREN, NODES,
                        BNClassifier, logit)
from .config import COST_THRESHOLD, N_FOLDS, N_REPEATS, RESULTS_DIR, SEED, TARGET
from .data import CATEGORICAL, FEATURES, discretize, load_raw
from .metrics import evaluate
from .nn_models import MLP_GRID_SMALL, TunedModel
from .sampling import CompiledBN

BN_MODELS = {"Expert-BN": "expert", "HC-BN": "hc", "NB-BN": "nb", "TAN-BN": "tan"}
NN_MODELS = {"LogReg": "lr", "MLP": "mlp"}
ALL_MODELS = list(BN_MODELS) + list(NN_MODELS)


# --------------------------------------------------------------------------
# Generic fit / predict wrapper working on the *raw* attribute frame
# --------------------------------------------------------------------------
class Model:
    """Uniform interface: fit(raw X, y) / predict_proba(raw X) -> P(bad)."""

    def __init__(self, name: str, seed: int = SEED, grid: dict | None = None):
        self.name = name
        self.seed = seed
        self.grid = grid

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "Model":
        t0 = time.perf_counter()
        if self.name in BN_MODELS:
            self.est = BNClassifier(BN_MODELS[self.name]).fit(discretize(X, y))
        else:
            kind = NN_MODELS[self.name]
            grid = self.grid if kind == "mlp" else None
            self.est = TunedModel(kind, grid=grid, seed=self.seed).fit(X, y)
        self.train_time = time.perf_counter() - t0
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.name in BN_MODELS:
            return self.est.predict_proba(discretize(X))
        return self.est.predict_proba(X)

    @property
    def is_bn(self) -> bool:
        return self.name in BN_MODELS


def _save(obj, name: str) -> None:
    path = RESULTS_DIR / name
    if isinstance(obj, pd.DataFrame):
        obj.to_csv(path, index=False)
    else:
        path.write_text(json.dumps(obj, indent=2, default=float))
    print(f"  saved {path.relative_to(RESULTS_DIR.parent)}")


# --------------------------------------------------------------------------
# RQ1 - predictive performance, calibration and computational cost
# --------------------------------------------------------------------------
def run_performance(n_folds: int = N_FOLDS, n_repeats: int = N_REPEATS) -> pd.DataFrame:
    X, y = load_raw()
    cv = RepeatedStratifiedKFold(n_splits=n_folds, n_repeats=n_repeats, random_state=SEED)
    rows, oof, hc_edges, mlp_params, lr_params = [], [], Counter(), Counter(), Counter()
    n_splits = n_folds * n_repeats
    for split, (tr, te) in enumerate(cv.split(X, y)):
        rep, fold = divmod(split, n_folds)
        Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y[tr], y[te]
        for name in ALL_MODELS:
            m = Model(name, seed=SEED + split).fit(Xtr, ytr)
            t0 = time.perf_counter()
            p = m.predict_proba(Xte)
            infer = (time.perf_counter() - t0) / len(Xte)
            row = {"model": name, "repeat": rep, "fold": fold, **evaluate(yte, p),
                   "train_time_s": m.train_time, "infer_ms_per_applicant": 1e3 * infer}
            if m.is_bn:
                row["n_params"] = m.est.n_parameters()
                row["n_edges"] = len(m.est.edges)
                row["mb_size"] = len(m.est.markov_blanket())
                # time of exact inference by Variable Elimination (fresh cache)
                m.est._cache.clear()
                sub = discretize(Xte.iloc[:100])
                t0 = time.perf_counter()
                m.est.predict_proba(sub, force_ve=True)
                row["ve_ms_per_query"] = 1e3 * (time.perf_counter() - t0) / len(sub)
                if name == "HC-BN":
                    hc_edges.update(tuple(sorted(e)) for e in m.est.edges)
            else:
                clf = m.est.pipeline.named_steps["clf"]
                row["n_params"] = (int(sum(c.size for c in clf.coefs_) +
                                       sum(b.size for b in clf.intercepts_))
                                   if name == "MLP" else int(clf.coef_.size + 1))
                (mlp_params if name == "MLP" else lr_params).update(
                    [json.dumps(m.est.best_params_, default=str)])
            rows.append(row)
            oof.extend({"model": name, "repeat": rep, "idx": int(i), "y": int(t),
                        "p": float(q)} for i, t, q in zip(te, yte, p))
        print(f"  split {split + 1}/{n_splits} done")
    df = pd.DataFrame(rows)
    _save(df, "performance_folds.csv")
    _save(pd.DataFrame(oof), "performance_oof_predictions.csv")
    _save({"hc_edge_frequency": {f"{a}--{b}": c / n_splits for (a, b), c in
                                 hc_edges.most_common()},
           "mlp_selected_params": dict(mlp_params), "lr_selected_params": dict(lr_params),
           "n_train": int(len(y) * (n_folds - 1) / n_folds), "n_test": int(len(y) / n_folds)},
          "performance_meta.json")
    return df


# --------------------------------------------------------------------------
# RQ3a - data efficiency
# --------------------------------------------------------------------------
def run_data_efficiency(fractions=(0.1, 0.25, 0.5, 1.0), n_sub: int = 3) -> pd.DataFrame:
    X, y = load_raw()
    cv = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    rows = []
    for fold, (tr, te) in enumerate(cv.split(X, y)):
        for frac in fractions:
            for s in range(n_sub if frac < 1 else 1):
                if frac < 1:
                    sub, _ = train_test_split(tr, train_size=frac, stratify=y[tr],
                                              random_state=SEED + 100 * fold + s)
                else:
                    sub = tr
                for name in ALL_MODELS:
                    m = Model(name, seed=SEED + s, grid=MLP_GRID_SMALL).fit(X.iloc[sub], y[sub])
                    p = m.predict_proba(X.iloc[te])
                    rows.append({"model": name, "fold": fold, "fraction": frac, "sub": s,
                                 "n_train": len(sub), **evaluate(y[te], p)})
        print(f"  fold {fold + 1}/{N_FOLDS} done")
    df = pd.DataFrame(rows)
    _save(df, "data_efficiency.csv")
    return df


# --------------------------------------------------------------------------
# RQ3b - missing information at prediction time
# --------------------------------------------------------------------------
def empirical_mi_ranking(Xd: pd.DataFrame) -> list[str]:
    """Attributes sorted by empirical mutual information with the class (training data)."""
    from sklearn.metrics import mutual_info_score
    mi = {}
    for f in FEATURES:
        ok = Xd[f].notna()
        mi[f] = mutual_info_score(Xd.loc[ok, TARGET], Xd.loc[ok, f])
    return sorted(mi, key=mi.get, reverse=True)


def run_missing(ks=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10), n_mask: int = 3,
                targeted_max: int = 5) -> pd.DataFrame:
    X, y = load_raw()
    cv = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    rows = []
    for fold, (tr, te) in enumerate(cv.split(X, y)):
        Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y[tr], y[te]
        models = {n: Model(n, seed=SEED + fold).fit(Xtr, ytr) for n in ALL_MODELS}
        Dtr = discretize(Xtr, ytr)
        modes = {c: Dtr[c].mode().iloc[0] for c in FEATURES}  # mode of observed values
        ranking = empirical_mi_ranking(Dtr)

        def score(Xmasked: pd.DataFrame, scenario: str, level: int, rep: int):
            for name, m in models.items():
                p = m.predict_proba(Xmasked)
                rows.append({"model": name, "fold": fold, "scenario": scenario,
                             "level": level, "rep": rep, **evaluate(yte, p)})
            # ablation: the Expert BN *without* marginalisation (mode imputation)
            D = discretize(Xmasked)
            p = models["Expert-BN"].est.predict_proba(D.fillna(modes))
            rows.append({"model": "Expert-BN (imputed)", "fold": fold, "scenario": scenario,
                         "level": level, "rep": rep, **evaluate(yte, p)})

        rng = np.random.default_rng(SEED + fold)
        for k in ks:
            for r in range(n_mask if k > 0 else 1):
                Xm = Xte.copy()
                vals = Xm.to_numpy(dtype=object)
                for i in range(len(Xm)):
                    hide = rng.choice(len(FEATURES), size=k, replace=False)
                    vals[i, hide] = np.nan
                Xm = pd.DataFrame(vals, columns=FEATURES, index=Xte.index)
                for c in FEATURES:
                    if c not in CATEGORICAL:
                        Xm[c] = Xm[c].astype(float)
                score(Xm, "random", k, r)
        for j in range(1, targeted_max + 1):
            Xm = Xte.copy()
            for c in ranking[:j]:
                Xm[c] = np.nan
            score(Xm, "targeted", j, 0)
        rows.append({"model": "_ranking", "fold": fold, "scenario": "targeted",
                     "level": -1, "rep": 0, "ranking": "|".join(ranking)})
        print(f"  fold {fold + 1}/{N_FOLDS} done")
    df = pd.DataFrame(rows)
    _save(df, "missing_information.csv")
    return df


# --------------------------------------------------------------------------
# Exact vs approximate inference
# --------------------------------------------------------------------------
def run_inference(n_applicants: int = 30, sizes=(100, 300, 1000, 3000, 10000, 30000),
                  n_seeds: int = 3) -> pd.DataFrame:
    X, y = load_raw()
    D = discretize(X, y)
    bn = BNClassifier("expert").fit(D)
    cb = CompiledBN(bn.model)
    rng0 = np.random.default_rng(SEED)
    complete = np.where(D[FEATURES].notna().all(axis=1))[0]  # full evidence = 11 attributes
    idx = rng0.choice(complete, size=n_applicants, replace=False)
    scenarios = {
        "partial (2 attributes)": ["credit_history", "property_area"],
        "partial (6 attributes)": ["credit_history", "property_area", "married", "education",
                                   "loan_amount", "applicant_income"],
        "full (11 attributes)": FEATURES,
    }
    rows = []
    for scen, attrs in scenarios.items():
        for i in idx:
            ev = {a: D.iloc[i][a] for a in attrs if isinstance(D.iloc[i][a], str)}
            t0 = time.perf_counter()
            bn._cache.clear()
            exact = bn.posterior_ve(ev)
            t_ve = time.perf_counter() - t0
            rows.append({"scenario": scen, "applicant": int(i), "method": "Variable Elimination",
                         "n": 0, "seed": 0, "estimate": exact, "abs_error": 0.0,
                         "time_s": t_ve, "accepted": np.nan, "ess": np.nan})
            for n in sizes:
                for s in range(n_seeds):
                    rng = np.random.default_rng(1000 * s + n)
                    t0 = time.perf_counter()
                    est, acc = cb.rejection_sampling(ev, n, rng)
                    t1 = time.perf_counter()
                    lw, ess = cb.likelihood_weighting(ev, n, rng)
                    t2 = time.perf_counter()
                    gb = cb.gibbs_sampling(ev, n, rng) if n <= 10000 else np.nan
                    t3 = time.perf_counter()
                    common = {"scenario": scen, "applicant": int(i), "n": n, "seed": s}
                    rows.append({**common, "method": "Rejection sampling", "estimate": est,
                                 "abs_error": abs(est - exact) if acc else np.nan,
                                 "time_s": t1 - t0, "accepted": acc, "ess": acc})
                    rows.append({**common, "method": "Likelihood weighting", "estimate": lw,
                                 "abs_error": abs(lw - exact), "time_s": t2 - t1,
                                 "accepted": n, "ess": ess})
                    if not np.isnan(gb):
                        rows.append({**common, "method": "Gibbs sampling", "estimate": gb,
                                     "abs_error": abs(gb - exact), "time_s": t3 - t2,
                                     "accepted": n, "ess": np.nan})
        print(f"  scenario {scen} done")
    df = pd.DataFrame(rows)
    _save(df, "inference_exact_vs_approx.csv")
    return df


# --------------------------------------------------------------------------
# RQ2 - interpretability
# --------------------------------------------------------------------------
class _Coder:
    """Encodes the raw frame as a float matrix (categoricals -> integer codes, NaN kept)."""

    def __init__(self, X: pd.DataFrame):
        self.cats = {c: sorted(X[c].dropna().unique()) for c in CATEGORICAL}

    def encode(self, X: pd.DataFrame) -> np.ndarray:
        M = X[FEATURES].copy()
        for c, cats in self.cats.items():
            M[c] = M[c].map({v: i for i, v in enumerate(cats)})
        return M.to_numpy(dtype=float)

    def decode(self, M: np.ndarray) -> pd.DataFrame:
        X = pd.DataFrame(M, columns=FEATURES)
        for c, cats in self.cats.items():
            X[c] = [np.nan if np.isnan(v) else cats[int(round(v))] for v in X[c]]
        return X


def permutation_importance(model: Model, X: pd.DataFrame, y: np.ndarray,
                           n_repeats: int = 20, seed: int = SEED) -> dict[str, float]:
    """Mean drop in ROC-AUC when one attribute is shuffled (attribute level)."""
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    base = roc_auc_score(y, model.predict_proba(X))
    imp = {}
    for c in FEATURES:
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[c] = rng.permutation(Xp[c].to_numpy())
            drops.append(base - roc_auc_score(y, model.predict_proba(Xp)))
        imp[c] = float(np.mean(drops))
    return imp


def shap_values(model: Model, coder: _Coder, X_bg: pd.DataFrame, X_exp: pd.DataFrame,
                seed: int = SEED) -> np.ndarray:
    """Attribute-level SHAP values (log-odds of *rejection*) with the permutation explainer."""
    import shap

    def f(M: np.ndarray) -> np.ndarray:
        return logit(model.predict_proba(coder.decode(M)))

    masker = shap.maskers.Independent(coder.encode(X_bg), max_samples=len(X_bg))
    explainer = shap.explainers.Permutation(f, masker, seed=seed)
    sv = explainer(coder.encode(X_exp), max_evals=10 * (2 * len(FEATURES) + 1),
                   silent=True)
    return sv.values


def _spearman(a: dict, b: dict) -> float:
    from scipy.stats import spearmanr
    keys = FEATURES
    return float(spearmanr([a[k] for k in keys], [b[k] for k in keys]).statistic)


def _topk(a: dict, k: int = 5) -> set:
    return set(sorted(a, key=a.get, reverse=True)[:k])


def run_interpretability(n_local: int = 200, n_bg: int = 100) -> dict:
    X, y = load_raw()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    Xtr, Xte = Xtr.reset_index(drop=True), Xte.reset_index(drop=True)
    models = {n: Model(n, seed=SEED).fit(Xtr, ytr) for n in
              ["Expert-BN", "HC-BN", "LogReg", "MLP"]}
    coder = _Coder(X)
    bg = Xtr.sample(n_bg, random_state=SEED)
    Xloc = Xte.iloc[:n_local]

    # ---------------------------------------------------- global importances
    glob: dict[str, dict[str, float]] = {}
    for bn_name in ["Expert-BN", "HC-BN"]:
        glob[f"{bn_name} | mutual information"] = models[bn_name].est.mutual_information()
    for name, m in models.items():
        glob[f"{name} | permutation"] = permutation_importance(m, Xte, yte)
        print(f"  permutation importance {name} done")

    # ------------------------------------------------------ local attributions
    local: dict[str, np.ndarray] = {}
    for name in ["Expert-BN", "MLP", "LogReg"]:
        t0 = time.perf_counter()
        local[f"{name} | SHAP"] = shap_values(models[name], coder, bg, Xloc)
        print(f"  SHAP {name} done ({time.perf_counter() - t0:.1f}s)")
    bn = models["Expert-BN"].est
    Dloc = discretize(Xloc)
    t0 = time.perf_counter()
    impact = np.array([[bn.evidence_impact(r).get(f, 0.0) for f in FEATURES]
                       for r in Dloc.to_dict(orient="records")])
    local["Expert-BN | evidence impact"] = impact
    print(f"  BN evidence impact done ({time.perf_counter() - t0:.1f}s)")
    for k, v in local.items():
        model_name, method = k.split(" | ")
        glob[f"{model_name} | mean |{method}|"] = dict(zip(FEATURES, np.abs(v).mean(0)))

    # ------------------------------------------------------- agreement
    names = list(glob)
    rank_corr = pd.DataFrame([[_spearman(glob[a], glob[b]) for b in names] for a in names],
                             index=names, columns=names)
    top5 = pd.DataFrame([[len(_topk(glob[a]) & _topk(glob[b])) / 5 for b in names]
                         for a in names], index=names, columns=names)

    from scipy.stats import spearmanr
    pairs = {
        "BN impact vs MLP SHAP": ("Expert-BN | evidence impact", "MLP | SHAP"),
        "BN SHAP vs MLP SHAP": ("Expert-BN | SHAP", "MLP | SHAP"),
        "BN impact vs BN SHAP": ("Expert-BN | evidence impact", "Expert-BN | SHAP"),
        "MLP SHAP vs LogReg SHAP": ("MLP | SHAP", "LogReg | SHAP"),
        "BN impact vs LogReg SHAP": ("Expert-BN | evidence impact", "LogReg | SHAP"),
    }
    local_rows = []
    for label, (a, b) in pairs.items():
        A, B = local[a], local[b]
        for i in range(len(A)):
            rho = spearmanr(A[i], B[i]).statistic
            ta = set(np.argsort(-np.abs(A[i]))[:3])
            tb = set(np.argsort(-np.abs(B[i]))[:3])
            sign = np.mean(np.sign(A[i][list(ta)]) == np.sign(B[i][list(ta)]))
            local_rows.append({"pair": label, "applicant": i, "spearman": rho,
                               "top3_overlap": len(ta & tb) / 3, "top3_sign_agreement": sign})
    local_df = pd.DataFrame(local_rows)

    # ------------------------------------------------------- case studies
    probs = {n: m.predict_proba(Xloc) for n, m in models.items()}
    pb, pm = probs["Expert-BN"], probs["MLP"]
    yl = yte[:n_local]
    cand = {
        "A (agreed rejection)": int(np.argmax(np.where(yl == 1, pb + pm, -1))),
        "B (agreed approval)": int(np.argmin(np.where(yl == 0, pb + pm, 9))),
        # decisions differ at the Bayes-optimal threshold; largest log-odds gap among them
        "C (disagreement)": int(np.argmax(np.where(
            (pb >= COST_THRESHOLD) != (pm >= COST_THRESHOLD),
            np.abs(logit(pb) - logit(pm)), -1))),
        "D (largest log-odds gap)": int(np.argmax(np.abs(logit(pb) - logit(pm)))),
    }
    cases = {}
    for label, i in cand.items():
        cases[label] = {
            "index_in_test": i, "true_label": "rejected" if yl[i] else "approved",
            "attributes": {k: (v if isinstance(v, str) else float(v))
                           for k, v in Xloc.iloc[i].to_dict().items()},
            "p_rejected": {n: float(p[i]) for n, p in probs.items()},
            "bn_impact": dict(zip(FEATURES, local["Expert-BN | evidence impact"][i])),
            "bn_shap": dict(zip(FEATURES, local["Expert-BN | SHAP"][i])),
            "mlp_shap": dict(zip(FEATURES, local["MLP | SHAP"][i])),
        }

    # MAP / diagnostic queries answered directly by the expert network
    big_loan = {"loan_amount": ">170", "applicant_income": "<=3000"}
    profile = ["credit_history", "property_area", "married"]
    diag = {
        "prior P(rejected)": bn.posterior_ve({}),
        "P(rejected | poor credit history)": bn.posterior_ve({"credit_history": "poor"}),
        "P(rejected | good credit history)": bn.posterior_ve({"credit_history": "good"}),
        "P(rejected | good history, semiurban, married)": bn.posterior_ve(
            {"credit_history": "good", "property_area": "semiurban", "married": "yes"}),
        "P(rejected | large loan, low income)": bn.posterior_ve(big_loan),
        "MAP(history, area, married | rejected)": bn.most_probable_explanation(
            profile, {TARGET: "rejected"}),
        "MAP(history, area, married | approved)": bn.most_probable_explanation(
            profile, {TARGET: "approved"}),
        "MAP(history, area, married | rejected, large loan, low income)":
            bn.most_probable_explanation(profile, {TARGET: "rejected", **big_loan}),
    }
    for lab in ("rejected", "approved"):
        q = bn._ve.query(["credit_history"], evidence={TARGET: lab}, show_progress=False)
        diag[f"P(credit history | {lab})"] = dict(zip(q.state_names["credit_history"],
                                                     map(float, q.values)))
    # does gender influence the decision? (it is outside the Markov blanket)
    diag["P(rejected | married, male)"] = bn.posterior_ve({"married": "yes", "gender": "male"})
    diag["P(rejected | married, female)"] = bn.posterior_ve({"married": "yes",
                                                             "gender": "female"})
    diag["P(rejected | male)"] = bn.posterior_ve({"gender": "male"})
    diag["P(rejected | female)"] = bn.posterior_ve({"gender": "female"})

    out = {"global": glob, "rank_corr": rank_corr.to_dict(), "top5_overlap": top5.to_dict(),
           "cases": cases, "diagnostic_queries": diag,
           "expert_markov_blanket": bn.markov_blanket(),
           "hc_edges_full_split": models["HC-BN"].est.edges,
           "test_auc": {n: float(evaluate(yl, p)["auc"]) for n, p in probs.items()}}
    _save(out, "interpretability.json")
    _save(local_df, "interpretability_local_agreement.csv")
    np.savez(RESULTS_DIR / "interpretability_local_values.npz", features=np.array(FEATURES),
             **{k.replace(" | ", "__").replace(" ", "_"): v for k, v in local.items()})
    return out


def run_ablation(ess_values=(1, 5, 20, 50)) -> pd.DataFrame:
    """Structure x prior-strength ablation of the Bayesian networks (same CV as RQ1)."""
    X, y = load_raw()
    variants = {
        "Expert (final)": ("custom", EXPERT_EDGES),
        "Expert, decision as effect of profile (first design)": ("custom",
                                                                 EXPERT_EDGES_CAUSAL),
        "Expert without attribute-attribute edges": (
            "custom", [(TARGET, c) for c in EXPERT_RISK_CHILDREN]),
        "Naive Bayes (all 11 attributes)": ("nb", None),
        "TAN": ("tan", None),
        "Hill Climbing + BIC": ("hc", None),
    }
    cv = RepeatedStratifiedKFold(n_splits=N_FOLDS, n_repeats=N_REPEATS, random_state=SEED)
    splits = list(cv.split(X, y))
    rows = []
    for vname, (struct, edges) in variants.items():
        for ess in ess_values:
            for split, (tr, te) in enumerate(splits):
                bn = BNClassifier(struct, ess=ess, edges=edges).fit(
                    discretize(X.iloc[tr], y[tr]))
                p = bn.predict_proba(discretize(X.iloc[te]))
                rows.append({"variant": vname, "ess": ess, "split": split,
                             "n_params": bn.n_parameters(), "n_edges": len(bn.edges),
                             "mb_size": len(bn.markov_blanket()), **evaluate(y[te], p)})
        print(f"  {vname} done")
    df = pd.DataFrame(rows)
    _save(df, "bn_ablation.csv")
    return df


def run_structures() -> dict:
    """Fit Expert and HC networks on all data (for the structure figures)."""
    X, y = load_raw()
    D = discretize(X, y)
    out = {}
    for name in BN_MODELS:
        bn = BNClassifier(BN_MODELS[name]).fit(D)
        out[name] = {"edges": bn.edges, "markov_blanket": bn.markov_blanket(),
                     "n_params": bn.n_parameters(), "timings": bn.timings}
    _save(out, "structures_full_data.json")
    return out


__all__ = ["run_performance", "run_data_efficiency", "run_missing", "run_inference",
           "run_interpretability", "run_structures", "NODES"]
