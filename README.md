# Bayesian Networks vs. Neural Networks for Credit Risk Assessment
### A Comparative Study of Interpretability and Performance

**Artificial Intelligence Fundamentals: course project, Università di Pisa (A.Y. 2026/27)**
Faseeh Ur Rehman · Matricola 741600 · Prof. Andrea Cossu

This project compares a **Bayesian network used as a probabilistic reasoning agent** with a
**feed-forward neural network** on the same loan-approval problem: the *Loan Prediction*
dataset (614 home-loan applications, 11 easy-to-understand attributes such as income, loan
amount, credit history and property area, with genuinely missing values; an assumed 5:1 cost
matrix). The comparison covers
**predictive performance, calibration, interpretability, data efficiency, robustness to
missing attributes and computational cost**.

* Final report (NeurIPS 2025 template): [`report/main.pdf`](report/main.pdf) (source: `report/main.tex`)
* Slides: [`presentation/slides.pptx`](presentation/slides.pptx) / [`presentation/slides.pdf`](presentation/slides.pdf)

---

## Course methodologies used

| Course topic | Where in the project |
|---|---|
| Bayesian networks: representation, CPTs, conditional independence, Markov blanket | `src/creditbn/bn_models.py` (hand-designed DAG, naive Bayes, TAN) |
| **Exact inference**: Variable Elimination | `BNClassifier.posterior_ve` (pgmpy VE) + vectorised Markov-blanket posterior (verified equal in `tests/`) |
| **Approximate inference**: rejection sampling, likelihood weighting, Gibbs sampling (MCMC) | `src/creditbn/sampling.py`, implemented from scratch |
| **Local search**: Hill Climbing over DAGs with the BIC score | `BNClassifier(structure="hc")` |
| Parameter learning with Dirichlet (BDeu) priors | `DiscreteBayesianEstimator` |
| Decision theory: Bayes-optimal decision under a cost matrix (threshold 1/6) | `config.py`, `metrics.py` |
| MAP / most probable explanation queries, diagnostic reasoning | `BNClassifier.most_probable_explanation`, `evidence_impact` |
| Neural network written from scratch: forward pass, back-propagation, gradient descent, weight decay, early stopping | `src/creditbn/simple_mlp.py` |
| Logistic regression baseline, hyper-parameter tuning | `src/creditbn/nn_models.py` |
| Post-hoc explainability (SHAP, permutation importance) | `experiments.run_interpretability` |

## Repository layout

```
├── run_experiments.py        # single entry point: experiments -> results -> figures -> tables
├── requirements.txt
├── data/raw/loan_prediction.csv  # the dataset (ships with the repo)
├── src/creditbn/
│   ├── config.py             # paths, seed, cost matrix, CV protocol
│   ├── data.py               # loading, readable labels, BN discretisation, NN preprocessing
│   ├── bn_models.py          # expert / Hill-Climbing / naive Bayes / TAN networks, inference, explanations
│   ├── sampling.py           # rejection sampling, likelihood weighting, Gibbs sampling
│   ├── simple_mlp.py         # the neural network, written from scratch in NumPy
│   ├── nn_models.py          # MLP and logistic regression pipelines + inner-CV tuning
│   ├── metrics.py            # accuracy, F1, AUC, cost, Brier, ECE, corrected t-test
│   ├── experiments.py        # all experiments (RQ1-RQ3, inference, ablation)
│   ├── plots.py              # figures (PDF + PNG)
│   └── tables.py             # LaTeX tables generated from the results
├── results/                  # raw results (CSV / JSON), one file per experiment
├── figures/                  # all figures
├── report/                   # LaTeX source of the report (+ generated tables)
├── presentation/             # slides + the script that builds them
└── tests/test_core.py        # correctness tests (VE = fast posterior, samplers converge, ...)
```

## How to run

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python -m pytest -q                  # 14 correctness checks (~10 s)
python run_experiments.py            # every experiment, figure and table (~10 min on a laptop)
python run_experiments.py --figures-only   # only redraw figures/tables from results/
python run_experiments.py --only performance missing   # a subset of the experiments
python presentation/build_slides.py --pdf  # rebuild the slides (+ PDF via PowerPoint on Windows)
```

To compile the report: `cd report && latexmk -pdf main.tex` (or `tectonic main.tex`). The report
reads figures from `../figures/`; on Overleaf, upload `report/` and also copy the `figures/` folder
into it (`\graphicspath` looks in both places).

All randomness is seeded (`config.SEED = 42`), so results are reproducible.

## How the neural network works

`src/creditbn/simple_mlp.py` (about 100 lines, NumPy only):

```
x (21 numbers) --W1,b1--> h = max(0, x·W1 + b1)  (H hidden ReLU neurons)
               --w2,b2--> p = sigmoid(h·w2 + b2) = P(rejected)

loss = mean cross-entropy(y, p) + l2/2 · (sum of squared weights)

repeat for each epoch:
    1. forward pass:   compute p for every training applicant
    2. backward pass:  back-propagation (chain rule) -> dLoss/dW for every weight
    3. update:         W <- W - 0.1 · dLoss/dW
    keep the weights with the lowest loss on 15% held-out applicants (early stopping)
```

`tests/test_core.py` checks the back-propagated gradients against numerical derivatives and
checks that the network can learn an XOR rule (impossible for a linear model).

## The dataset

| Attribute | Meaning | BN states |
|---|---|---|
| Gender, Married, Dependents, Education, Self-employed | applicant profile | as in the data |
| Applicant / co-applicant income | monthly income | 4 bins (≈ quartiles) |
| Loan amount | thousands | ≤100 / 101–130 / 131–170 / >170 |
| Loan term | months | <30 / 30 / >30 years |
| Credit history | meets the lender's guidelines? | good / poor |
| Property area | location of the property | urban / semiurban / rural |
| **Decision** (class) | the lender's decision | approved (422) / rejected (192) |

134 applications have at least one missing value (e.g. credit history unknown for 50). They are
kept: the Bayesian networks marginalise the gaps, the neural models impute them.

## Experimental protocol (summary)

* **Same splits for every model**: repeated stratified 5-fold CV (3 repeats = 15 train/test splits).
* **Bayesian networks**: numeric attributes discretised into readable bins; CPTs estimated with
  a BDeu prior (ESS = 5) from all rows in which each CPT's variables are observed.
* **Neural network (MLP)**: our own NumPy implementation with one hidden layer of ReLU neurons
  and a sigmoid output, trained by full-batch gradient descent on the cross-entropy loss with
  back-propagation, weight decay and early stopping (see below). Hidden size and weight decay
  are chosen by inner 3-fold CV on log-loss.
* **Logistic regression**: scikit-learn, C chosen the same way. Both models use log-transform +
  standardisation + one-hot encoding + imputation inside the pipeline.
* **Decisions**: P(rejected) ≥ 1/6, the Bayes-optimal threshold for the assumed 5:1 cost matrix
  (approving a risky applicant costs 5, rejecting a good one 1); other ratios are analysed too.
* **Significance**: Nadeau–Bengio corrected resampled t-test.

## Main results

Full analysis in `report/main.pdf`. Mean over 15 CV splits (cost = average cost per applicant at
the Bayes-optimal threshold 1/6; rejecting everybody costs 0.687):

| Model | Accuracy | AUC | Cost ↓ | Brier ↓ | ECE ↓ |
|---|---|---|---|---|---|
| Expert-BN (hand-designed) | 0.795 | 0.764 | **0.638** | 0.157 | 0.077 |
| HC-BN (Hill Climbing + BIC) | **0.809** | 0.720 | 0.676 | 0.153 | **0.044** |
| NB-BN (naive Bayes) | 0.803 | **0.773** | 0.649 | **0.152** | 0.070 |
| TAN-BN | 0.778 | 0.739 | 0.680 | 0.170 | 0.094 |
| Logistic regression | 0.807 | 0.759 | 0.655 | 0.153 | 0.063 |
| MLP (from scratch) | 0.801 | 0.762 | 0.649 | 0.156 | 0.076 |

**Key findings**

1. **RQ1:** the BNs are as accurate as the MLP and logistic regression (no AUC difference is
   significant); the hand-designed BN has the lowest cost. Without its attribute–attribute edges
   it reaches AUC 0.786, the best of the study, using 35 parameters and no protected attribute.
   Hill Climbing + BIC keeps only ~1.5 attributes in the Markov blanket of the decision.
2. **Decision theory beats model choice:** the threshold 1/6 instead of 0.5 cuts the cost of every
   model by 24–29%. The margin over trivial policies depends strongly on the assumed cost ratio.
3. **Inference:** Variable Elimination answers a query in < 1 ms; rejection sampling keeps only
   0.05% of the samples with full evidence; likelihood weighting and Gibbs converge as 1/√N.
4. **RQ2:** all methods rank credit history first. BN explanations from exact inference match SHAP
   on the same network (median ρ = 0.96) and can be traced to single CPT cells (revealing both a
   useful amount × term interaction and over-confidence from a 3-applicant cell).
5. **RQ3:** with only 49 training applicants all models except TAN learn a useful rule (AUC ≈ 0.69–0.70).
   With attributes hidden, BNs fall back to cautious prior-driven decisions (cost ≈ 0.69), whereas
   the imputing MLP's cost rises to 1.45.

## Dataset

Loan Prediction practice problem (Dream Housing Finance), Analytics Vidhya,
<https://datahack.analyticsvidhya.com/contest/practice-problem-loan-prediction-iii/>, also
available on Kaggle. The training file (614 rows) is included in `data/raw/`.
