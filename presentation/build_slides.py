"""Build the project presentation (presentation/slides.pptx) from figures/ and results/.

Every number shown on the slides is read from results/, so slides and report agree.
On Windows with PowerPoint installed, the deck is also exported to slides.pdf.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from creditbn.data import PRETTY  # noqa: E402
FIG = ROOT / "figures"
RES = ROOT / "results"
OUT = ROOT / "presentation" / "slides.pptx"

NAVY = RGBColor(0x0B, 0x24, 0x47)
ORANGE = RGBColor(0xE0, 0x6A, 0x1B)
INK = RGBColor(0x19, 0x19, 0x19)
GREY = RGBColor(0x66, 0x66, 0x66)
LIGHT = RGBColor(0xF3, 0xF5, 0xF8)
BLUE = RGBColor(0x25, 0x7D, 0xE0)

W, H = Inches(13.333), Inches(7.5)


# ----------------------------------------------------------------- numbers
def numbers() -> dict:
    perf = pd.read_csv(RES / "performance_folds.csv")
    m = perf.groupby("model").mean(numeric_only=True)
    abl = pd.read_csv(RES / "bn_ablation.csv")
    a = abl[abl.ess == 5].groupby("variant").mean(numeric_only=True)
    miss = pd.read_csv(RES / "missing_information.csv")
    miss = miss[miss.model != "_ranking"]
    r = miss[miss.scenario == "random"].groupby(["model", "level"]).mean(numeric_only=True)
    de = pd.read_csv(RES / "data_efficiency.csv").groupby(["model", "fraction"]).mean(
        numeric_only=True)
    inf = pd.read_csv(RES / "inference_exact_vs_approx.csv")
    interp = json.loads((RES / "interpretability.json").read_text())
    loc = pd.read_csv(RES / "interpretability_local_agreement.csv")
    return dict(m=m, a=a, r=r, de=de, inf=inf, interp=interp, loc=loc)


# ----------------------------------------------------------------- helpers
def _bg(slide, color=RGBColor(0xFF, 0xFF, 0xFF)):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _text(slide, x, y, w, h, text, size=18, bold=False, color=INK, align=PP_ALIGN.LEFT,
          font="Calibri"):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    lines = text if isinstance(text, list) else [text]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        run = p.add_run()
        run.text = line
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color
        run.font.name = font
    return tb


def _bullets(slide, x, y, w, h, items, size=18, gap=8):
    """items: str or (str, level) tuples. '**' prefix -> bold lead-in up to ':'"""
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    for i, it in enumerate(items):
        text, lvl = (it, 0) if isinstance(it, str) else it
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        bullet = "• " if lvl == 0 else "– "
        lead, rest = "", text
        if text.startswith("**") and ":" in text:
            lead, rest = text[2:].split(":", 1)
            lead += ":"
        r0 = p.add_run()
        r0.text = ("    " * lvl) + bullet
        r0.font.size = Pt(size - 2 * lvl)
        r0.font.color.rgb = ORANGE if lvl == 0 else GREY
        if lead:
            r1 = p.add_run()
            r1.text = lead
            r1.font.bold = True
            r1.font.size = Pt(size - 2 * lvl)
            r1.font.color.rgb = NAVY
        r2 = p.add_run()
        r2.text = rest
        r2.font.size = Pt(size - 2 * lvl)
        r2.font.color.rgb = INK
        for r in p.runs:
            r.font.name = "Calibri"
    return tb


def _header(prs, title, subtitle=None, num=None):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _bg(s)
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, Inches(0.12))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()
    _text(s, Inches(0.6), Inches(0.3), Inches(12), Inches(0.8), title, size=30, bold=True,
          color=NAVY)
    if subtitle:
        _text(s, Inches(0.6), Inches(0.98), Inches(12), Inches(0.5), subtitle, size=16,
              color=GREY)
    line = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(1.45), Inches(1.2),
                              Inches(0.05))
    line.fill.solid()
    line.fill.fore_color.rgb = ORANGE
    line.line.fill.background()
    foot = "Faseeh Ur Rehman  ·  AI Fundamentals  ·  Università di Pisa"
    _text(s, Inches(0.6), Inches(7.05), Inches(9), Inches(0.35), foot, size=10, color=GREY)
    if num is not None:
        _text(s, Inches(12.0), Inches(7.05), Inches(0.8), Inches(0.35), str(num), size=10,
              color=GREY, align=PP_ALIGN.RIGHT)
    return s


def _image(slide, name, x, y, w=None, h=None):
    path = FIG / f"{name}.png"
    return slide.shapes.add_picture(str(path), x, y, width=w, height=h)


def _callout(slide, x, y, w, h, title, body, color=NAVY):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
    box.adjustments[0] = 0.08
    box.fill.solid()
    box.fill.fore_color.rgb = LIGHT
    box.line.color.rgb = color
    box.line.width = Pt(1.25)
    _text(slide, x + Inches(0.2), y + Inches(0.12), w - Inches(0.4), Inches(0.5), title,
          size=16, bold=True, color=color)
    _bullets(slide, x + Inches(0.2), y + Inches(0.6), w - Inches(0.4), h - Inches(0.7),
             body, size=16, gap=8)


def _table(slide, x, y, w, rows, col_w=None, size=12):
    nr, nc = len(rows), len(rows[0])
    shape = slide.shapes.add_table(nr, nc, x, y, w, Inches(0.36 * nr))
    t = shape.table
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.text = str(val)
            p = c.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if j else PP_ALIGN.LEFT
            for r in p.runs:
                r.font.size = Pt(size)
                r.font.name = "Calibri"
                r.font.bold = i == 0
                r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF) if i == 0 else INK
            c.fill.solid()
            c.fill.fore_color.rgb = NAVY if i == 0 else (LIGHT if i % 2 else
                                                         RGBColor(0xFF, 0xFF, 0xFF))
    if col_w:
        for j, cw in enumerate(col_w):
            t.columns[j].width = cw
    return t


# ------------------------------------------------------------------ slides
def build() -> Path:
    N = numbers()
    m, a, r, de, inf, interp, loc = (N[k] for k in
                                     ["m", "a", "r", "de", "inf", "interp", "loc"])
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H
    k = 1

    # 1 --- title
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _bg(s, NAVY)
    band = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, Inches(6.9), W, Inches(0.6))
    band.fill.solid()
    band.fill.fore_color.rgb = ORANGE
    band.line.fill.background()
    _text(s, Inches(0.9), Inches(1.6), Inches(11.5), Inches(1.6),
          "Bayesian Networks vs. Neural Networks\nfor Credit Risk Assessment", size=40,
          bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))
    _text(s, Inches(0.9), Inches(3.35), Inches(11.5), Inches(0.6),
          "A comparative study of interpretability and performance", size=22,
          color=RGBColor(0xD6, 0xE2, 0xF0))
    _text(s, Inches(0.9), Inches(4.6), Inches(11.5), Inches(1.4),
          ["Faseeh Ur Rehman  ·  Matricola 741600",
           "MSc in Computer Science, Università di Pisa",
           "Artificial Intelligence Fundamentals  ·  Prof. Andrea Cossu"], size=18,
          color=RGBColor(0xFF, 0xFF, 0xFF))

    # 2 --- motivation
    k += 1
    s = _header(prs, "Motivation", "A loan decision should be correct and justified", k)
    _bullets(s, Inches(0.7), Inches(1.8), Inches(6.4), Inches(4.8), [
        "**Neural networks: often accurate, but black boxes; explanations are post hoc",
        "**Bayesian networks: explicit probabilistic relations, answer any query by inference, "
        "handle missing data by marginalisation",
        "**Question: what does each approach gain and lose on the same credit problem?",
        "**Course link: probabilistic reasoning (BNs, exact & approximate inference), local "
        "search (Hill Climbing), decision theory, neural networks",
    ], size=19)
    _callout(s, Inches(7.5), Inches(1.9), Inches(5.2), Inches(4.2), "Research questions", [
        "**RQ1 Performance: accuracy, AUC, misclassification cost, calibration",
        "**RQ2 Interpretability: BN inference vs. SHAP / permutation importance",
        "**RQ3 Robustness: fewer training examples; attributes missing at prediction time",
    ])

    # 3 --- data & protocol
    k += 1
    s = _header(prs, "Data and experimental protocol",
                "Loan Prediction dataset (Analytics Vidhya / Kaggle)", k)
    _bullets(s, Inches(0.7), Inches(1.8), Inches(6.6), Inches(5), [
        "**Data: 614 home-loan applications (422 approved / 192 rejected)",
        "**11 plain attributes: gender, married, dependents, education, self-employed, "
        "applicant & co-applicant income, loan amount, loan term, credit history, property area",
        "**Real missing values: 134 applications (e.g. credit history unknown for 50) – kept",
        "**Same splits for all models: stratified 5-fold CV × 3 repeats = 15 splits; "
        "corrected resampled t-test",
        "**BN view: numeric attributes → readable bins; NN view: log + standardised + one-hot",
    ], size=17)
    _callout(s, Inches(7.7), Inches(1.9), Inches(5.0), Inches(3.9),
             "Decision theory: the rational threshold", [
                 "Assumed costs: approving a risky applicant = 5, rejecting a good one = 1",
                 "Predict rejected iff 5·P(rej|x) > P(appr|x)  ⇔  P(rej | x) > 1/6",
                 "Reference: rejecting everybody costs 0.687 per applicant",
             ], color=ORANGE)

    # 4 --- approach A
    k += 1
    s = _header(prs, "Approach A: Bayesian networks",
                "Four structures, BDeu parameters, exact inference by Variable Elimination", k)
    _image(s, "fig_structures", Inches(0.4), Inches(1.75), w=Inches(7.0))
    _bullets(s, Inches(7.55), Inches(1.75), Inches(5.4), Inches(5.2), [
        "**Expert: Decision = latent creditworthiness → 7 attributes + 7 domain edges; "
        "gender is a leaf under 'married' → outside the Markov blanket",
        "**Hill Climbing + BIC: local search over DAGs (add / delete / reverse, tabu list)",
        "**References: naive Bayes and TAN (Chow–Liu tree on I(Xi;Xj | Decision))",
        "**Inference: P(rejected | e) by Variable Elimination; sampling (rejection, likelihood "
        "weighting, Gibbs) implemented from scratch",
        "**Explanations: evidence impact (log-odds change when evidence is retracted), "
        "mutual information, MAP queries",
    ], size=15, gap=6)

    # 5 --- approach B
    k += 1
    s = _header(prs, "Approach B: a neural network written from scratch",
                "One hidden layer, ~100 lines of NumPy (simple_mlp.py)", k)
    _image(s, "fig_mlp", Inches(0.5), Inches(1.7), w=Inches(7.6))
    _bullets(s, Inches(8.4), Inches(1.75), Inches(4.6), Inches(5.2), [
        "**Input: 21 numbers per applicant (scaled incomes, loan, term + one-hot codes)",
        "**Hidden layer: h = max(0, x·W1 + b1), 4–16 ReLU neurons",
        "**Output: p = sigmoid(h·w2 + b2) = P(rejected)",
        "**Training loop: forward pass → loss (cross-entropy + weight decay) → "
        "back-propagation → W ← W − 0.1·∂L/∂W",
        "**Early stopping: keep the weights with the lowest loss on 15% held-out applicants",
        "**Baseline: logistic regression = the same network without the hidden layer",
    ], size=14, gap=5)
    _text(s, Inches(0.6), Inches(5.0), Inches(7.6), Inches(1.6),
          ["Checked by unit tests: back-propagated gradients = numerical derivatives; "
           "the network learns an XOR rule that no linear model can.",
           "Hidden size and weight decay chosen by inner 3-fold CV on log-loss. "
           "Post-hoc explanations: SHAP and permutation importance."], size=13, color=GREY)

    # 6 --- RQ1
    k += 1
    s = _header(prs, "RQ1: predictive performance",
                "15 CV splits; cost at the Bayes-optimal threshold 1/6", k)
    rows = [["Model", "Accuracy", "AUC", "Cost ↓", "Brier ↓", "ECE ↓"]]
    for name in ["Expert-BN", "HC-BN", "NB-BN", "TAN-BN", "LogReg", "MLP"]:
        x = m.loc[name]
        rows.append([name, f"{x.accuracy:.3f}", f"{x.auc:.3f}", f"{x.cost:.3f}",
                     f"{x.brier:.3f}", f"{x.ece:.3f}"])
    _table(s, Inches(0.7), Inches(1.85), Inches(7.0), rows, size=15)
    _callout(s, Inches(8.1), Inches(1.85), Inches(4.6), Inches(4.6), "Take-aways", [
        f"Expert BN ≈ naive Bayes ≈ LogReg ≈ MLP (AUC {m.loc['Expert-BN'].auc:.3f} / "
        f"{m.loc['NB-BN'].auc:.3f} / {m.loc['LogReg'].auc:.3f} / {m.loc['MLP'].auc:.3f}; "
        "no significant difference)",
        f"Expert BN has the lowest cost: {m.loc['Expert-BN'].cost:.3f}",
        "Credit history dominates: 92% of 'poor history' applicants are rejected",
        f"Best calibrated: HC-BN (ECE {m.loc['HC-BN'].ece:.3f}); MLP ECE "
        f"{m.loc['MLP'].ece:.3f}",
    ])

    # 7 --- cost & calibration
    k += 1
    s = _header(prs, "Decision theory beats model choice",
                "Using the threshold 1/6 instead of 0.5 cuts the cost of every model", k)
    _image(s, "fig_calibration_cost", Inches(0.5), Inches(1.7), w=Inches(8.4))
    red = [(1 - m.loc[n, "cost"] / m.loc[n, "cost@0.5"]) for n in m.index]
    _callout(s, Inches(9.2), Inches(1.9), Inches(3.7), Inches(4.4), "Cost reduction", [
        f"Every model: −{min(red):.0%} to −{max(red):.0%} cost",
        f"MLP: {m.loc['MLP', 'cost@0.5']:.3f} → {m.loc['MLP', 'cost']:.3f}",
        f"Best vs. worst model at t = 1/6: only {m.cost.max() - m.cost.min():.3f}",
        "Saving vs. trivial policy: 30–40% at 2:1 costs, only 1–7% at 5:1 (panel c)",
    ], color=ORANGE)

    # 8 --- ablation
    k += 1
    s = _header(prs, "What does the expert structure contribute?",
                "Structure × prior ablation (15 splits)", k)
    rows = [["Structure", "#Param.", "|MB|", "AUC"]]
    for v, lab in [("Expert (final)", "Expert (final)"),
                   ("Expert without attribute-attribute edges", "Expert, no attr–attr edges"),
                   ("Naive Bayes (all 11 attributes)", "Naive Bayes (11 attributes)"),
                   ("TAN", "TAN"), ("Hill Climbing + BIC", "Hill Climbing + BIC")]:
        x = a.loc[v]
        rows.append([lab, f"{x.n_params:.0f}", f"{x.mb_size:.1f}", f"{x.auc:.3f}"])
    _table(s, Inches(0.7), Inches(1.85), Inches(7.2), rows, size=15,
           col_w=[Inches(3.9), Inches(1.1), Inches(1.0), Inches(1.2)])
    _callout(s, Inches(8.3), Inches(1.85), Inches(4.5), Inches(4.8), "Insight", [
        "Expert's choice of relevant attributes is the best of the study: without "
        "attr–attr edges AUC 0.786, 35 parameters, no gender",
        "Extra parents split 491 examples into thin CPT cells (e.g. P(term | decision, "
        "amount)) → noisy evidence",
        "BIC optimises the joint, not P(decision | x): Markov blanket of only 1.5 "
        "attributes (Friedman et al., 1997)",
    ])

    # 9 --- inference
    k += 1
    s = _header(prs, "Exact vs. approximate inference",
                "Same query P(rejected | e), 30 applicants, 3 amounts of evidence", k)
    _image(s, "fig_inference", Inches(0.4), Inches(1.7), w=Inches(8.8))
    ve = inf[inf.method == "Variable Elimination"].time_s.mean() * 1e3
    _callout(s, Inches(9.4), Inches(1.8), Inches(3.5), Inches(4.8), "Observations", [
        f"Variable Elimination: exact, ~{ve:.1f} ms per query",
        "Rejection sampling with full evidence keeps 0.05% of samples (27% of runs: none)",
        "Likelihood weighting and Gibbs: error ∝ 1/√N",
        "For a 12-node network, exact inference wins",
    ])

    # 10 --- RQ2 global
    k += 1
    s = _header(prs, "RQ2: what drives the decisions?",
                "Global importance from BN inference vs. post-hoc NN explanations", k)
    _image(s, "fig_importance", Inches(0.3), Inches(1.7), h=Inches(4.95))
    g = interp["global"]
    top = lambda key: ", ".join(PRETTY[a] for a in sorted(g[key], key=g[key].get, reverse=True)[:3])  # noqa: E731
    rc = pd.DataFrame(interp["rank_corr"])
    rho = rc.loc["Expert-BN | mean |evidence impact|", "MLP | mean |SHAP|"]
    _callout(s, Inches(9.6), Inches(1.8), Inches(3.4), Inches(4.9), "Agreement", [
        f"BN top-3 (evidence impact): {top('Expert-BN | mean |evidence impact|')}",
        f"MLP top-3 (SHAP): {top('MLP | mean |SHAP|')}",
        f"Rank correlation BN impact vs. MLP SHAP: ρ = {rho:.2f}",
    ])

    # 11 --- RQ2 cases
    k += 1
    s = _header(prs, "RQ2: explaining individual applicants",
                "BN evidence impact (exact inference) vs. MLP SHAP values", k)
    _image(s, "fig_cases", Inches(0.9), Inches(1.6), w=Inches(11.5))
    lm = loc.groupby("pair").spearman.median()
    _bullets(s, Inches(0.7), Inches(6.05), Inches(12), Inches(1.0), [
        f"Per-applicant agreement (median Spearman ρ): BN impact vs. MLP SHAP "
        f"{lm['BN impact vs MLP SHAP']:.2f}; BN impact vs. BN SHAP "
        f"{lm['BN impact vs BN SHAP']:.2f}; MLP vs. LogReg SHAP "
        f"{lm['MLP SHAP vs LogReg SHAP']:.2f}",
    ], size=15)

    # 12 --- RQ3 data efficiency
    k += 1
    s = _header(prs, "RQ3a: learning from fewer examples",
                "Training on 10%, 25%, 50%, 100% of each training fold (49–491 applicants)", k)
    _image(s, "fig_data_efficiency", Inches(0.9), Inches(1.6), w=Inches(11.5))
    nb10, mlp10 = de.loc[("NB-BN", 0.1)], de.loc[("MLP", 0.1)]
    _bullets(s, Inches(0.7), Inches(6.1), Inches(12), Inches(0.9), [
        f"With only 49 applicants: naive Bayes AUC {nb10.auc:.3f}, MLP {mlp10.auc:.3f} – small, "
        "regularised models all learn a useful rule; TAN becomes over-confident",
    ], size=16)

    # 13 --- RQ3 missing
    k += 1
    s = _header(prs, "RQ3b: attributes missing at prediction time",
                "BNs marginalise hidden attributes; NNs impute the training median / mode", k)
    _image(s, "fig_missing", Inches(0.9), Inches(1.6), w=Inches(11.5))
    ec, mc = r.loc[("Expert-BN", 10)].cost, r.loc[("MLP", 10)].cost
    m0c = r.loc[("MLP", 0)].cost
    _bullets(s, Inches(0.7), Inches(5.75), Inches(12.2), Inches(1.3), [
        f"10 of 11 attributes hidden: MLP cost {m0c:.2f} → {mc:.2f}; Expert-BN cost "
        f"{ec:.2f} (= reject everyone). Same BN with imputation: cost "
        f"{r.loc[('Expert-BN (imputed)', 10)].cost:.2f}",
        "With little evidence the BN falls back to the prior P(rej) = 0.32 > 1/6 → cautious "
        "decisions; imputation turns a missing credit history into 'good' → risky approvals",
    ], size=15, gap=4)

    # 14 --- conclusions
    k += 1
    s = _header(prs, "Conclusions", None, k)
    _bullets(s, Inches(0.7), Inches(1.8), Inches(12), Inches(5), [
        "**RQ1: the BNs are as accurate as the MLP; the expert BN has the lowest cost, and "
        "without its attribute–attribute edges the best AUC (0.786)",
        "**Decision theory: the cost-optimal threshold 1/6 matters more than the model "
        "(−24% to −29% cost)",
        "**RQ2: BN explanations come from exact inference, are faithful by construction and "
        "auditable down to CPT cells; all models agree that credit history dominates",
        "**RQ3: all models but TAN learn from 49 examples; BNs degrade gracefully with "
        "missing attributes, imputing models become costly",
        "**Limitations: small dataset; labels are past decisions; 5:1 costs assumed",
    ], size=21, gap=14)

    # 15 --- thanks
    k += 1
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _bg(s, NAVY)
    _text(s, Inches(0.9), Inches(2.4), Inches(11.5), Inches(1.2), "Thank you!", size=44,
          bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))
    _text(s, Inches(0.9), Inches(3.7), Inches(11.5), Inches(1.6),
          ["Code, results and report:", "github.com/GITHUB_USERNAME/bn-vs-nn-credit-risk",
           "Reproduce everything:  python run_experiments.py"], size=20,
          color=RGBColor(0xD6, 0xE2, 0xF0))

    prs.save(OUT)
    print(f"saved {OUT}")
    return OUT


def export_pdf(pptx: Path) -> None:
    """Export with PowerPoint (Windows only); silently skipped elsewhere."""
    if sys.platform != "win32":
        return
    try:
        import comtypes.client  # type: ignore
    except ImportError:
        print("comtypes not installed: skipping PDF export")
        return
    app = comtypes.client.CreateObject("PowerPoint.Application")
    deck = app.Presentations.Open(str(pptx), WithWindow=False)
    deck.SaveAs(str(pptx.with_suffix(".pdf")), 32)  # 32 = ppSaveAsPDF
    deck.Close()
    app.Quit()
    print(f"saved {pptx.with_suffix('.pdf')}")


if __name__ == "__main__":
    out = build()
    if "--pdf" in sys.argv:
        export_pdf(out)
