"""All figures of the report (PDF for LaTeX + PNG for slides), drawn from results/."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import COST_FN, COST_FP, COST_THRESHOLD, FIGURES_DIR, RESULTS_DIR, TARGET  # noqa: E402
from .data import FEATURES, PRETTY  # noqa: E402

# Validated categorical palette (fixed order, colour follows the entity) +
# secondary encoding (marker / line style) so identity is never colour-only.
STYLE = {
    "Expert-BN": dict(color="#257de0", marker="o", ls="-"),
    "HC-BN": dict(color="#00b894", marker="D", ls="-"),
    "NB-BN": dict(color="#6a4ce2", marker="v", ls="-"),
    "TAN-BN": dict(color="#f2a600", marker="P", ls="-"),
    "LogReg": dict(color="#008a17", marker="s", ls="--"),
    "MLP": dict(color="#f47230", marker="^", ls="--"),
    "Expert-BN (imputed)": dict(color="#257de0", marker="o", ls=":", mfc="white"),
}
ORDER = ["Expert-BN", "HC-BN", "NB-BN", "TAN-BN", "LogReg", "MLP"]
TEXT, GRID = "#191919", "#d9d9d9"

plt.rcParams.update({
    "font.family": "serif", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.edgecolor": "#888888", "axes.linewidth": 0.6, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6,
    "lines.markersize": 5, "savefig.bbox": "tight", "savefig.dpi": 220,
    "text.color": TEXT, "axes.labelcolor": TEXT,
})


def _save(fig, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES_DIR / f"{name}.{ext}")
    plt.close(fig)
    print(f"  figure {name}")


def _reject_all_cost() -> float:
    """Cost per applicant of the trivial policy "reject everyone"."""
    from .data import load_raw
    _, y = load_raw()
    return float(COST_FP * (1 - y.mean()))


def _read(name: str):
    path = RESULTS_DIR / name
    if not path.exists():
        return None
    return json.loads(path.read_text()) if path.suffix == ".json" else pd.read_csv(path)


# ---------------------------------------------------------------- structures
def _layered_layout(g: nx.DiGraph) -> dict:
    """Top-down layered layout: layer = longest path from a source; nodes ordered
    by the mean x of their parents (reduces crossings); wide layers staggered."""
    layer = {}
    for n in nx.topological_sort(g):
        preds = list(g.predecessors(n))
        layer[n] = 0 if not preds else 1 + max(layer[q] for q in preds)
    # isolated nodes go to the last layer so they do not crowd the top row
    last = max(layer.values())
    for n in g.nodes:
        if g.degree(n) == 0:
            layer[n] = last
    pos: dict = {}
    for l in sorted(set(layer.values())):
        nodes = [n for n in layer if layer[n] == l]
        def key(n):
            xs = [pos[q][0] for q in g.predecessors(n) if q in pos]
            return (np.mean(xs) if xs else 0.5, n)
        nodes.sort(key=key)
        k = len(nodes)
        for i, n in enumerate(nodes):
            x = (i + 0.5) / k
            stagger = (0.32 if i % 2 else -0.32) if k > 6 else 0.0
            pos[n] = (x, -l * 1.25 + stagger)
    return pos


# Hand-tuned layout of the expert network (no edge crosses a label).
EXPERT_POS = {
    TARGET: (0.50, 0.0), "self_employed": (0.90, 0.0),
    "credit_history": (0.08, -1.25), "property_area": (0.23, -1.25),
    "married": (0.36, -1.25), "education": (0.72, -1.25),
    "gender": (0.10, -2.5), "dependents": (0.25, -2.5),
    "coapplicant_income": (0.47, -2.5), "applicant_income": (0.85, -2.5),
    "loan_amount": (0.70, -3.75), "loan_term": (0.88, -5.0),
}


def _draw_bn(ax, edges, title, mb, pos=None):
    """Draw a DAG with readable boxed labels."""
    from matplotlib.patches import FancyArrowPatch
    g = nx.DiGraph()
    g.add_nodes_from(FEATURES + [TARGET])
    g.add_edges_from([tuple(e) for e in edges])
    if pos is None or set(pos) != set(g.nodes):
        pos = _layered_layout(g)
    for a, b in g.edges:
        ax.add_patch(FancyArrowPatch(pos[a], pos[b], arrowstyle="-|>", mutation_scale=6,
                                     color="#8a8a8a", lw=0.55, shrinkA=7, shrinkB=7,
                                     zorder=1))
    for n, (x, y) in pos.items():
        fc = "#ec4647" if n == TARGET else ("#cfe3fa" if n in mb else "#f3f3f3")
        ec = "#b32a2a" if n == TARGET else ("#257de0" if n in mb else "#999999")
        ax.text(x, y, PRETTY[n], ha="center", va="center", fontsize=6,
                color="white" if n == TARGET else TEXT, zorder=3,
                fontweight="bold" if n == TARGET else "normal",
                bbox=dict(boxstyle="round,pad=0.25", fc=fc, ec=ec, lw=0.6))
    ys = [y for _, y in pos.values()]
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(min(ys) - 0.5, max(ys) + 0.5)
    ax.set_title(title, loc="left")
    ax.axis("off")


def fig_structures() -> None:
    s = _read("structures_full_data.json")
    if s is None:
        return
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.0), gridspec_kw={"height_ratios": [1.15, 1]})
    fig.subplots_adjust(hspace=0.12)
    _draw_bn(axes[0], s["Expert-BN"]["edges"],
             f"(a) Hand-designed network ({s['Expert-BN']['n_params']:.0f} free param.)",
             s["Expert-BN"]["markov_blanket"], pos=EXPERT_POS)
    _draw_bn(axes[1], s["HC-BN"]["edges"],
             f"(b) Hill Climbing + BIC, all data ({s['HC-BN']['n_params']:.0f} free param.)",
             s["HC-BN"]["markov_blanket"])
    fig.text(0.5, 0.0, "red = Decision (class);  blue = Markov blanket of the decision "
             "(the only attributes that influence a fully observed prediction)",
             ha="center", fontsize=7)
    _save(fig, "fig_structures")


# --------------------------------------------------------------- performance
def fig_performance() -> None:
    df = _read("performance_folds.csv")
    if df is None:
        return
    metrics = [("auc", "ROC-AUC  (higher is better)"),
               ("cost", "Cost per applicant @ t=1/6  (lower)"),
               ("brier", "Brier score  (lower)")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.1), sharey=True)
    for ax, (m, lab) in zip(axes, metrics):
        for j, name in enumerate(ORDER):
            v = df.loc[df.model == name, m]
            st = STYLE[name]
            ax.errorbar(v.mean(), j, xerr=v.std(), fmt=st["marker"], color=st["color"],
                        ecolor=st["color"], elinewidth=1.2, capsize=2.5, ms=6)
        ax.set_xlabel(lab)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(ORDER)), ORDER)
    axes[0].invert_yaxis()
    _save(fig, "fig_performance")


def fig_calibration() -> None:
    oof = _read("performance_oof_predictions.csv")
    if oof is None:
        return
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.75), constrained_layout=True)
    ax = axes[0]
    ax.plot([0, 1], [0, 1], color="#999999", lw=0.8, ls=":")
    bins = np.linspace(0, 1, 11)
    for name in ORDER:
        d = oof[oof.model == name]
        idx = np.clip(np.digitize(d.p, bins[1:-1]), 0, 9)
        g = d.groupby(idx).agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
        g = g[g.n >= 10]
        st = STYLE[name]
        ax.plot(g.p, g.y, marker=st["marker"], ls=st["ls"], color=st["color"], label=name, ms=4)
    ax.set_xlabel("Mean predicted P(rejected)")
    ax.set_ylabel("Observed fraction rejected")
    ax.set_title("(a) Reliability (out-of-fold)", fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax = axes[1]
    ts = np.linspace(0.02, 0.9, 89)
    for name in ORDER:
        d = oof[oof.model == name]
        c = [(COST_FN * ((d.y == 1) & (d.p < t)).sum() +
              COST_FP * ((d.y == 0) & (d.p >= t)).sum()) / len(d) for t in ts]
        st = STYLE[name]
        ax.plot(ts, c, ls=st["ls"], color=st["color"], label=name, lw=1.3)
    ax.axvline(COST_THRESHOLD, color="#555555", lw=0.8, ls=":")
    ax.axvline(0.5, color="#bbbbbb", lw=0.8, ls=":")
    ax.text(COST_THRESHOLD + 0.01, ax.get_ylim()[1] * 0.97, "t = 1/6\n(Bayes-optimal)",
            fontsize=6.5, va="top")
    ax.text(0.51, ax.get_ylim()[1] * 0.97, "t = 0.5", fontsize=6.5, va="top")
    ax.set_xlabel("Decision threshold t on P(rejected)")
    ax.set_ylabel("Cost per applicant (5:1 costs)")
    ax.set_title("(b) Cost vs. threshold", fontsize=8)
    # (c) sensitivity to the assumed cost ratio r = cost(FN) / cost(FP): each model
    # uses its Bayes-optimal threshold 1/(1+r); saving w.r.t. the best trivial policy
    ax = axes[2]
    ratios = np.linspace(1, 10, 37)
    for name in ORDER:
        d = oof[oof.model == name]
        y, p = d.y.to_numpy(), d.p.to_numpy()
        sav = []
        for r in ratios:
            t = 1 / (1 + r)
            c = (r * ((y == 1) & (p < t)).sum() + ((y == 0) & (p >= t)).sum()) / len(y)
            trivial = min((y == 0).mean(), r * (y == 1).mean())
            sav.append(100 * (1 - c / trivial))
        st = STYLE[name]
        ax.plot(ratios, sav, ls=st["ls"], color=st["color"], label=name, lw=1.3)
    ax.axhline(0, color="#555555", lw=0.8)
    ax.axvline(COST_FN / COST_FP, color="#555555", lw=0.8, ls=":")
    ax.text(COST_FN / COST_FP + 0.15, ax.get_ylim()[1] * 0.95, "5:1", fontsize=6.5, va="top")
    ax.set_xlabel("Cost ratio  FN : FP")
    ax.set_ylabel("Saving vs. best trivial policy (%)")
    ax.set_title("(c) Sensitivity to the cost ratio", fontsize=8)
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=6, frameon=False, fontsize=7)
    _save(fig, "fig_calibration_cost")


# ------------------------------------------------------------ data efficiency
def fig_data_efficiency() -> None:
    df = _read("data_efficiency.csv")
    if df is None:
        return
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), constrained_layout=True)
    for ax, (m, lab) in zip(axes, [("auc", "ROC-AUC"), ("cost", "Cost per applicant"),
                                   ("log_loss", "Log-loss")]):
        for name in ORDER:
            g = df[df.model == name].groupby("fraction")[m]
            mu, sd = g.mean(), g.std()
            st = STYLE[name]
            ax.plot(mu.index * 100, mu, marker=st["marker"], ls=st["ls"], color=st["color"],
                    label=name, ms=4)
        ax.set_xscale("log")
        ax.set_xticks([10, 25, 50, 100], ["10%", "25%", "50%", "100%"])
        ax.minorticks_off()
        ax.set_xlabel(f"Training data used (of {round(df[df.fraction == 1].n_train.mean())})")
        ax.set_ylabel(lab)
    ra = _reject_all_cost()
    axes[1].axhline(ra, color="#555555", lw=0.8, ls=":")
    axes[1].text(10.5, ra + 0.01, "reject everyone", fontsize=6, color="#555555")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=6, frameon=False, fontsize=7)
    _save(fig, "fig_data_efficiency")


# ------------------------------------------------------- missing information
def fig_missing() -> None:
    df = _read("missing_information.csv")
    if df is None:
        return
    df = df[df.model != "_ranking"]
    names = ORDER + ["Expert-BN (imputed)"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), constrained_layout=True)
    for ax, (scen, m, title) in zip(axes, [
            ("random", "auc", "(a) AUC, random attributes hidden"),
            ("random", "cost", "(b) Cost, random attributes hidden"),
            ("targeted", "auc", "(c) AUC, most informative hidden")]):
        d = df[df.scenario == scen]
        if scen == "targeted":
            base = df[(df.scenario == "random") & (df.level == 0)].assign(level=0)
            d = pd.concat([base, d])
        for name in names:
            g = d[d.model == name].groupby("level")[m].mean()
            st = STYLE[name]
            ax.plot(g.index, g, marker=st["marker"], ls=st["ls"], color=st["color"],
                    mfc=st.get("mfc", st["color"]), label=name, ms=3.5)
        if m == "cost":
            ra = _reject_all_cost()
            ax.axhline(ra, color="#555555", lw=0.8, ls=":")
            ax.text(3.0, ra - 0.05, f"reject everyone ({ra:.2f})", fontsize=6,
                    color="#555555")
        ax.set_xlabel("attributes hidden per applicant" if scen == "random"
                      else "top-MI attributes hidden (all applicants)")
        ax.set_ylabel("ROC-AUC" if m == "auc" else "Cost per applicant")
        ax.set_title(title, fontsize=8)
    axes[0].legend(frameon=False, fontsize=5.8, ncol=1, loc="lower left")
    _save(fig, "fig_missing")


# --------------------------------------------------------------- inference
def fig_inference() -> None:
    df = _read("inference_exact_vs_approx.csv")
    if df is None:
        return
    meth = {"Rejection sampling": dict(color="#ec4647", marker="x", ls="-"),
            "Likelihood weighting": dict(color="#257de0", marker="o", ls="-"),
            "Gibbs sampling": dict(color="#008a17", marker="s", ls="--")}
    scen = list(dict.fromkeys(df.scenario))
    fig, axes = plt.subplots(1, len(scen), figsize=(7.2, 2.3), sharey=True)
    for ax, s in zip(axes, scen):
        d = df[(df.scenario == s) & (df.n > 0)]
        for mname, st in meth.items():
            g = d[d.method == mname].groupby("n")["abs_error"].mean()
            g = g.dropna()
            if len(g):
                ax.plot(g.index, g, label=mname, **st, ms=4)
        nn = np.array(sorted(d.n.unique()))
        ax.plot(nn, 0.5 / np.sqrt(nn), color="#aaaaaa", lw=0.8, ls=":", label=r"$\propto 1/\sqrt{N}$")
        acc = d[d.method == "Rejection sampling"].groupby("n")["accepted"].mean() / nn
        title = "Evidence: " + s.replace(" (", ", ").rstrip(")")
        if 10000 in acc.index:
            title += f"\nrejection acceptance (N=$10^4$): {acc.loc[10000]:.2%}"
        ax.set_title(title, fontsize=7)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Number of samples N")
    axes[0].set_ylabel("|estimate - exact VE|  (mean)")
    axes[0].legend(frameon=False, fontsize=6)
    _save(fig, "fig_inference")


# --------------------------------------------------------- interpretability
GLOBAL_COLS = {
    "Expert-BN | mutual information": "BN: mutual inf.",
    "Expert-BN | mean |evidence impact|": "BN: |evidence impact|",
    "Expert-BN | mean |SHAP|": "BN: |SHAP|",
    "Expert-BN | permutation": "BN: permutation",
    "MLP | mean |SHAP|": "MLP: |SHAP|",
    "MLP | permutation": "MLP: permutation",
    "LogReg | mean |SHAP|": "LogReg: |SHAP|",
    "LogReg | permutation": "LogReg: permutation",
}


def _global_frame(res) -> pd.DataFrame:
    G = pd.DataFrame({lab: res["global"][k] for k, lab in GLOBAL_COLS.items()
                      if k in res["global"]})
    G = G.clip(lower=0)
    return G / G.max()


def fig_importance() -> None:
    res = _read("interpretability.json")
    if res is None:
        return
    G = _global_frame(res)
    order = G.mean(axis=1).sort_values(ascending=False).index
    G = G.loc[order]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.9), gridspec_kw={"width_ratios": [1.05, 1]},
                             constrained_layout=True)
    ax = axes[0]
    im = ax.imshow(G.to_numpy(), cmap="Blues", aspect="auto", vmin=0, vmax=1)
    ax.set_yticks(range(len(G)), [PRETTY[f] for f in G.index], fontsize=6.5)
    ax.set_xticks(range(G.shape[1]), G.columns, rotation=40, ha="right", fontsize=6.5)
    ax.grid(False)
    ax.set_xlabel("(a) Global importance per method (column max = 1)", fontsize=7.5)
    cb = fig.colorbar(im, ax=ax, location="top", shrink=0.5, pad=0.01, aspect=30)
    cb.ax.tick_params(labelsize=5.5)
    ax = axes[1]
    R = pd.DataFrame(res["rank_corr"])
    keys = [k for k in GLOBAL_COLS if k in R.index]
    R = R.loc[keys, keys]
    labs = [GLOBAL_COLS[k] for k in keys]
    im = ax.imshow(R.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    for i in range(len(keys)):
        for j in range(len(keys)):
            v = R.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.2,
                    color="white" if abs(v) > 0.6 else TEXT)
    ax.set_xticks(range(len(keys)), labs, rotation=40, ha="right", fontsize=6.2)
    ax.set_yticks(range(len(keys)), labs, fontsize=6.2)
    ax.grid(False)
    ax.set_xlabel("(b) Spearman rank agreement between methods", fontsize=7.5)
    ax.xaxis.set_label_position("top")
    _save(fig, "fig_importance")


def fig_local_agreement() -> None:
    df = _read("interpretability_local_agreement.csv")
    if df is None:
        return
    pairs = list(dict.fromkeys(df.pair))
    fig, ax = plt.subplots(figsize=(3.5, 2.0))
    data = [df[df.pair == p].spearman.dropna() for p in pairs]
    bp = ax.boxplot(data, vert=False, widths=0.55, patch_artist=True, showfliers=False)
    for b in bp["boxes"]:
        b.set(facecolor="#a8cdf5", edgecolor="#257de0", linewidth=0.8)
    for k in ("medians",):
        for l in bp[k]:
            l.set(color="#191919", linewidth=1.2)
    ax.set_yticks(range(1, len(pairs) + 1), pairs, fontsize=6.5)
    ax.set_xlabel("Per-applicant Spearman correlation of attributions")
    ax.invert_yaxis()
    _save(fig, "fig_local_agreement")


def fig_cases() -> None:
    res = _read("interpretability.json")
    if res is None:
        return
    cases = {k: v for k, v in res["cases"].items() if not k.startswith("D")}
    fig, axes = plt.subplots(1, len(cases), figsize=(7.2, 2.7), constrained_layout=True)
    for ax, (label, c) in zip(axes, cases.items()):
        bn = pd.Series(c["bn_impact"])
        mlp = pd.Series(c["mlp_shap"])
        top = (bn.abs() + mlp.abs()).sort_values(ascending=False).index[:7][::-1]
        y = np.arange(len(top))
        ax.barh(y + 0.19, bn[top], height=0.36, color=STYLE["Expert-BN"]["color"],
                label="BN evidence impact")
        ax.barh(y - 0.19, mlp[top], height=0.36, color=STYLE["MLP"]["color"],
                label="MLP SHAP", hatch="////", edgecolor="white", linewidth=0)
        ax.axvline(0, color="#555555", lw=0.6)
        ax.set_yticks(y, [PRETTY[t] for t in top], fontsize=6.3)
        ax.grid(axis="y", visible=False)
        pb, pm = c["p_rejected"]["Expert-BN"], c["p_rejected"]["MLP"]
        ax.set_title(f"{label}\ntrue: {c['true_label']}; P(rej.) BN {pb:.2f} | MLP {pm:.2f}",
                     fontsize=7)
        ax.set_xlabel("log-odds towards rejection", fontsize=7)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=2, frameon=False, fontsize=7)
    _save(fig, "fig_cases")


ABL_STYLE = {
    "Expert (final)": dict(color="#257de0", marker="o", ls="-"),
    "Expert, decision as effect of profile (first design)": dict(
        color="#257de0", marker="o", ls=":", mfc="white"),
    "Expert without attribute-attribute edges": dict(color="#ee7fac", marker="X", ls="-"),
    "Naive Bayes (all 11 attributes)": dict(color="#6a4ce2", marker="v", ls="-"),
    "TAN": dict(color="#f2a600", marker="P", ls="-"),
    "Hill Climbing + BIC": dict(color="#00b894", marker="D", ls="-"),
}


def fig_ablation() -> None:
    df = _read("bn_ablation.csv")
    if df is None:
        return
    fig, ax = plt.subplots(figsize=(3.4, 3.1), constrained_layout=True)
    for v, st in ABL_STYLE.items():
        g = df[df.variant == v].groupby("ess").auc.mean()
        ax.plot(g.index, g, label=v, ms=4.5, **st)
    ax.set_xscale("log")
    ess = sorted(df.ess.unique())
    ax.set_xticks(ess, [str(e) for e in ess])
    ax.minorticks_off()
    ax.set_xlabel("BDeu equivalent sample size (prior strength)")
    ax.set_ylabel("ROC-AUC (15 CV splits)")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=1,
               frameon=False, fontsize=5.8)
    _save(fig, "fig_ablation")


def fig_mlp() -> None:
    """(a) The neural network drawn as a diagram; (b) its training curve on one split."""
    from matplotlib.patches import FancyBboxPatch
    from sklearn.model_selection import train_test_split

    from .config import SEED
    from .data import load_raw
    from .nn_models import make_mlp

    X, y = load_raw()
    Xtr, _, ytr, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    pipe = make_mlp(SEED).set_params(clf__n_hidden=8, clf__l2=0.01).fit(Xtr[FEATURES], ytr)
    net = pipe.named_steps["clf"]
    n_in = net.params_["W1"].shape[0]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.55), gridspec_kw={"width_ratios": [1.35, 1]},
                             constrained_layout=True)
    ax = axes[0]
    ax.set_xlim(-1.05, 3.2)
    ax.set_ylim(-0.8, 10.4)
    ax.axis("off")
    show_in = 9                                   # input neurons drawn (rest as dots)
    y_in = np.linspace(0.3, 8.9, show_in)
    y_hid = np.linspace(1.2, 8.0, 8)
    y_out = [4.6]
    w = net.params_["W1"]
    for i, yi in enumerate(y_in):
        for j, yh in enumerate(y_hid):
            wij = w[min(i, n_in - 1), j]
            ax.plot([0.25, 1.45], [yi, yh], color="#257de0" if wij > 0 else "#f47230",
                    lw=0.25 + 0.9 * min(abs(wij), 1.5) / 1.5, alpha=0.55, zorder=1)
    for j, yh in enumerate(y_hid):
        wj = net.params_["w2"][j]
        ax.plot([1.55, 2.6], [yh, y_out[0]], color="#257de0" if wj > 0 else "#f47230",
                lw=0.4 + 1.6 * min(abs(wj), 2) / 2, alpha=0.8, zorder=1)
    for yi in y_in:
        ax.scatter(0.2, yi, s=42, color="#f3f3f3", edgecolor="#777777", lw=0.6, zorder=3)
    ax.text(0.2, -0.45, "...", ha="center", fontsize=8)
    for yh in y_hid:
        ax.scatter(1.5, yh, s=70, color="#cfe3fa", edgecolor="#257de0", lw=0.8, zorder=3)
    ax.scatter(2.65, y_out[0], s=150, color="#ec4647", edgecolor="#b32a2a", lw=0.8, zorder=3)
    ax.text(0.2, 9.35, f"input x\n({n_in} numbers)", ha="center", fontsize=6.5)
    ax.text(1.5, 9.35, "hidden layer\n8 ReLU neurons", ha="center", fontsize=6.5)
    ax.text(2.65, 9.35, "output\nsigmoid", ha="center", fontsize=6.5)
    ax.text(2.65, 3.6, "P(rejected)", ha="center", fontsize=6.5)
    ax.text(0.85, -0.65, r"$h=\max(0,\,xW_1+b_1)$", ha="center", fontsize=6.5)
    ax.text(2.15, -0.65, r"$p=\sigma(h\cdot w_2+b_2)$", ha="center", fontsize=6.5)
    ax.text(-0.05, 4.6, "income, loan,\ncredit history,\narea, ...\n(scaled /\none-hot)",
            ha="right", va="center", fontsize=5.6, color="#555555")
    ax.set_title("(a) The network (line width = |weight|; blue +, orange −)", fontsize=7.5,
                 pad=8)

    ax = axes[1]
    hist = np.array(net.history_)
    ep = np.arange(1, len(hist) + 1)
    ax.plot(ep, hist[:, 0], color="#257de0", ls="-", label="training loss")
    ax.plot(ep, hist[:, 1], color="#f47230", ls="--", label="validation loss (15% held out)")
    ax.axvline(net.best_epoch_ + 1, color="#555555", lw=0.8, ls=":")
    ax.text(net.best_epoch_ + 1, ax.get_ylim()[1], f" kept weights\n (epoch {net.best_epoch_ + 1})",
            fontsize=6, va="top")
    ax.set_xlabel("Epoch (one gradient-descent step on all training data)")
    ax.set_ylabel("Cross-entropy loss")
    ax.set_title("(b) Training with early stopping", fontsize=7.5)
    ax.legend(frameon=False, fontsize=6, loc="center right")
    _save(fig, "fig_mlp")


def make_all() -> None:
    for f in (fig_mlp, fig_structures, fig_performance, fig_calibration, fig_data_efficiency,
              fig_missing, fig_inference, fig_importance, fig_local_agreement, fig_cases,
              fig_ablation):
        try:
            f()
        except Exception as exc:  # keep going, report the problem
            print(f"  !! {f.__name__} failed: {exc!r}")
