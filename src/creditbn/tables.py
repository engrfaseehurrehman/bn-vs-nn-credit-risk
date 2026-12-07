"""LaTeX tables generated from results/ (included verbatim by report/main.tex).

Generating the tables from the saved results guarantees that every number in the
report is exactly the number produced by the experiments.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import RESULTS_DIR, TABLES_DIR
from .data import PRETTY
from .metrics import corrected_resampled_ttest

ORDER = ["Expert-BN", "HC-BN", "NB-BN", "TAN-BN", "LogReg", "MLP"]


def _read(name):
    p = RESULTS_DIR / name
    if not p.exists():
        return None
    return json.loads(p.read_text()) if p.suffix == ".json" else pd.read_csv(p)


def _write(name: str, body: str) -> None:
    (TABLES_DIR / f"{name}.tex").write_text(body, encoding="utf-8")
    print(f"  table {name}")


def _fmt(mu, sd, best=False, digits=3):
    s = f"{mu:.{digits}f}" + (f"\\,$\\pm$\\,{sd:.{digits}f}" if sd is not None else "")
    return f"\\textbf{{{s}}}" if best else s


def tab_performance() -> None:
    df = _read("performance_folds.csv")
    if df is None:
        return
    cols = [("accuracy", "Acc.", max), ("f1", "F1", max), ("auc", "AUC", max),
            ("cost", "Cost", min), ("cost@0.5", "Cost@0.5", min), ("brier", "Brier", min),
            ("ece", "ECE", min)]
    g = df.groupby("model")
    lines = []
    for name in ORDER:
        d = g.get_group(name)
        cells = []
        for c, _, best_fn in cols:
            means = g[c].mean()
            best = np.isclose(d[c].mean(), best_fn(means))
            cells.append(_fmt(d[c].mean(), d[c].std(), best))
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    head = " & ".join(h for _, h, _ in cols)
    body = (r"\begin{tabular}{l" + "c" * len(cols) + "}\n\\toprule\nModel & " + head +
            r" \\" + "\n\\midrule\n" + "\n".join(lines[:4]) + "\n\\midrule\n" +
            "\n".join(lines[4:]) + "\n\\bottomrule\n\\end{tabular}\n")
    _write("tab_performance", body)

    # computational cost
    lines = []
    for name in ORDER:
        d = g.get_group(name)
        ve = d["ve_ms_per_query"].mean() if "ve_ms_per_query" in d and d[
            "ve_ms_per_query"].notna().any() else np.nan
        lines.append(
            f"{name} & {d.n_params.mean():.0f} & {d.train_time_s.mean():.2f} & "
            f"{d.infer_ms_per_applicant.mean():.3f} & "
            + ("--" if np.isnan(ve) else f"{ve:.2f}") + r" \\")
    body = ("\\begin{tabular}{lcccc}\n\\toprule\nModel & \\#Param. & Train (s) & "
            "Predict (ms/appl.) & VE (ms/query)" + r" \\" + "\n\\midrule\n" +
            "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    _write("tab_compute", body)

    # significance (corrected resampled t-test), each model vs MLP and vs NB-BN
    meta = _read("performance_meta.json")
    ntr, nte = meta["n_train"], meta["n_test"]
    rows = []
    for ref in ["MLP", "LogReg"]:
        for name in ORDER:
            if name == ref:
                continue
            a = df[df.model == name].sort_values(["repeat", "fold"])
            b = df[df.model == ref].sort_values(["repeat", "fold"])
            cells = []
            for m in ["auc", "cost", "brier"]:
                diff = a[m].mean() - b[m].mean()
                _, p = corrected_resampled_ttest(a[m].to_numpy(), b[m].to_numpy(), ntr, nte)
                star = "$^{*}$" if p < 0.05 else ""
                ptxt = "$<$0.01" if p < 0.01 else f"{p:.2f}"
                cells.append(f"{diff:+.3f} ({ptxt}){star}")
            rows.append(f"{name} vs {ref} & " + " & ".join(cells) + r" \\")
    body = ("\\begin{tabular}{lccc}\n\\toprule\nComparison & $\\Delta$AUC ($p$) & "
            "$\\Delta$Cost ($p$) & $\\Delta$Brier ($p$)" + r" \\" + "\n\\midrule\n" +
            "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    _write("tab_significance", body)


def native_missing_summary() -> pd.DataFrame | None:
    """Out-of-fold AUC / cost on applications with vs. without native missing values.

    Metrics are computed per CV repeat on the pooled out-of-fold predictions, then
    averaged over the repeats.
    """
    from .data import load_raw
    from .metrics import evaluate
    oof = _read("performance_oof_predictions.csv")
    if oof is None:
        return None
    X, _ = load_raw()
    incomplete = X.isna().any(axis=1).to_numpy()
    rows = []
    for name in ORDER:
        for subset, mask in [("complete", ~incomplete), ("incomplete", incomplete)]:
            vals = []
            for _, d in oof[oof.model == name].groupby("repeat"):
                d = d[mask[d.idx.to_numpy()]]
                vals.append(evaluate(d.y.to_numpy(), d.p.to_numpy()))
            v = pd.DataFrame(vals).mean()
            rows.append({"model": name, "subset": subset, "n": int(mask.sum()),
                         "auc": v.auc, "cost": v.cost, "brier": v.brier})
    return pd.DataFrame(rows)


def tab_native_missing() -> None:
    df = native_missing_summary()
    if df is None:
        return
    n_c = df[df.subset == "complete"].n.iloc[0]
    n_i = df[df.subset == "incomplete"].n.iloc[0]
    lines = []
    for name in ORDER:
        c = df[(df.model == name) & (df.subset == "complete")].iloc[0]
        i = df[(df.model == name) & (df.subset == "incomplete")].iloc[0]
        lines.append(f"{name} & {c.auc:.3f} & {i.auc:.3f} & {i.auc - c.auc:+.3f} & "
                     f"{c.cost:.3f} & {i.cost:.3f}" + r" \\")
    body = ("\\begin{tabular}{lccccc}\n\\toprule\n"
            f"& \\multicolumn{{3}}{{c}}{{AUC}} & \\multicolumn{{2}}{{c}}{{Cost}}" + r" \\" +
            "\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\n"
            f"Model & complete ($n$={n_c}) & incomplete ($n$={n_i}) & $\\Delta$ & "
            "complete & incomplete" + r" \\" + "\n\\midrule\n" +
            "\n".join(lines[:4]) + "\n\\midrule\n" + "\n".join(lines[4:]) +
            "\n\\bottomrule\n\\end{tabular}\n")
    _write("tab_native_missing", body)


def tab_data_efficiency() -> None:
    df = _read("data_efficiency.csv")
    if df is None:
        return
    fr = sorted(df.fraction.unique())
    lines = []
    for name in ORDER:
        d = df[df.model == name]
        cells = []
        for m in ["auc", "cost"]:
            for f in fr:
                cells.append(f"{d[d.fraction == f][m].mean():.3f}")
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    hdr = " & ".join(f"{int(f * 100)}\\%" for f in fr)
    body = ("\\begin{tabular}{l" + "c" * (2 * len(fr)) + "}\n\\toprule\n" +
            f"& \\multicolumn{{{len(fr)}}}{{c}}{{AUC}} & \\multicolumn{{{len(fr)}}}{{c}}{{Cost}}"
            + r" \\" + f"\n\\cmidrule(lr){{2-{1 + len(fr)}}}\\cmidrule(lr){{{2 + len(fr)}-"
            f"{1 + 2 * len(fr)}}}\nModel & {hdr} & {hdr}" + r" \\" + "\n\\midrule\n" +
            "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    _write("tab_data_efficiency", body)


def tab_missing() -> None:
    df = _read("missing_information.csv")
    if df is None:
        return
    rank = df[df.model == "_ranking"].ranking.iloc[0].split("|")
    df = df[df.model != "_ranking"]
    names = ORDER + ["Expert-BN (imputed)"]
    lv_r = [0, 2, 4, 6, 8, 10]
    lv_t = [1, 2, 3]
    lines = []
    for name in names:
        d = df[df.model == name]
        cells = [f"{d[(d.scenario == 'random') & (d.level == k)].auc.mean():.3f}" for k in lv_r]
        cells += [f"{d[(d.scenario == 'targeted') & (d.level == k)].auc.mean():.3f}"
                  for k in lv_t]
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    body = ("\\begin{tabular}{l" + "c" * (len(lv_r) + len(lv_t)) + "}\n\\toprule\n"
            f"& \\multicolumn{{{len(lv_r)}}}{{c}}{{Random: \\# attributes hidden}} & "
            f"\\multicolumn{{{len(lv_t)}}}{{c}}{{Targeted: top-$j$ hidden}}" + r" \\" +
            f"\n\\cmidrule(lr){{2-{1 + len(lv_r)}}}\\cmidrule(lr){{{2 + len(lv_r)}-"
            f"{1 + len(lv_r) + len(lv_t)}}}\nModel & " +
            " & ".join(map(str, lv_r)) + " & " + " & ".join(map(str, lv_t)) + r" \\" +
            "\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    _write("tab_missing", body)
    (TABLES_DIR / "missing_ranking.tex").write_text(
        r"\newcommand{\missingranking}{" + ", ".join(PRETTY[r] for r in rank[:3]) + "}\n",
        encoding="utf-8")


def tab_inference() -> None:
    df = _read("inference_exact_vs_approx.csv")
    if df is None:
        return
    lines = []
    for s in dict.fromkeys(df.scenario):
        d = df[df.scenario == s]
        ve_t = d[d.method == "Variable Elimination"].time_s.mean() * 1e3
        lines.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{Evidence: {s}}} -- exact VE: "
                     f"{ve_t:.1f} ms/query}}" + r" \\")
        for m in ["Rejection sampling", "Likelihood weighting", "Gibbs sampling"]:
            cells = []
            for n in [1000, 10000]:
                x = d[(d.method == m) & (d.n == n)]
                if len(x) == 0:
                    cells.append("--")
                    continue
                err = x.abs_error.mean()
                cells.append("n/a" if np.isnan(err) else f"{err:.4f}")
            x = d[(d.method == m) & (d.n == 10000)]
            acc = (f"{x.accepted.mean() / 10000:.2%}".replace("%", "\\%")
                   if m == "Rejection sampling" else
                   (f"ESS {x.ess.mean():.0f}" if m == "Likelihood weighting" else "--"))
            t = x.time_s.mean() * 1e3 if len(x) else np.nan
            lines.append(f"\\quad {m} & {cells[0]} & {cells[1]} & {acc} & {t:.1f}" + r" \\")
    body = ("\\begin{tabular}{lcccc}\n\\toprule\nMethod & MAE ($N$=$10^3$) & "
            "MAE ($N$=$10^4$) & Accept./ESS & ms ($N$=$10^4$)" + r" \\" + "\n\\midrule\n" +
            "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    _write("tab_inference", body)


def tab_ablation() -> None:
    df = _read("bn_ablation.csv")
    if df is None:
        return
    g = df.groupby(["variant", "ess"], sort=False)
    lines = []
    for v in dict.fromkeys(df.variant):
        d5 = df[(df.variant == v) & (df.ess == 5)]
        best = df[df.variant == v].groupby("ess").auc.mean()
        lines.append(f"{v} & {d5.n_params.mean():.0f} & {d5.mb_size.mean():.1f} & "
                     f"{d5.auc.mean():.3f} & {d5.cost.mean():.3f} & {d5.brier.mean():.3f} & "
                     f"{best.max():.3f} ({best.idxmax()})" + r" \\")
    body = ("\\begin{tabular}{lcccccc}\n\\toprule\nStructure & \\#Param. & $|$MB$|$ & AUC & "
            "Cost & Brier & best AUC (ESS)" + r" \\" + "\n\\midrule\n" + "\n".join(lines) +
            "\n\\bottomrule\n\\end{tabular}\n")
    _write("tab_ablation", body)


def tab_local_agreement() -> None:
    df = _read("interpretability_local_agreement.csv")
    if df is None:
        return
    lines = []
    for p in dict.fromkeys(df.pair):
        d = df[df.pair == p]
        lines.append(f"{p} & {d.spearman.median():.2f} & {d.spearman.mean():.2f} & "
                     f"{d.top3_overlap.mean():.2f} & {d.top3_sign_agreement.mean():.2f}" + r" \\")
    body = ("\\begin{tabular}{lcccc}\n\\toprule\nAttribution pair & median $\\rho$ & "
            "mean $\\rho$ & top-3 overlap & sign agreement" + r" \\" + "\n\\midrule\n" +
            "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    _write("tab_local_agreement", body)


def make_all() -> None:
    for f in (tab_performance, tab_native_missing, tab_data_efficiency, tab_missing,
              tab_inference, tab_ablation,
              tab_local_agreement):
        try:
            f()
        except Exception as exc:
            print(f"  !! {f.__name__} failed: {exc!r}")
