"""Global configuration: paths, seeds and the cost matrix."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "raw"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
TABLES_DIR = ROOT / "report" / "tables"

DATA_FILE = "loan_prediction.csv"
# Public mirror of the Kaggle / Analytics Vidhya "Loan Prediction" training set
# (only used if data/raw/loan_prediction.csv is missing; the file ships with the repo).
DATA_URL = ("https://raw.githubusercontent.com/shrikant-temburwar/"
            "Loan-Prediction-Dataset/master/train.csv")

SEED = 42

# Name of the class variable. Positive class (1) = the loan was *rejected*
# (the bank judged the applicant too risky).
TARGET = "status"
POS_LABEL = "rejected"
NEG_LABEL = "approved"

# Cost matrix (rows = actual, cols = predicted). Approving an applicant who should
# be rejected is assumed five times as costly as turning away a good applicant,
# the convention of the Statlog credit benchmark (a modelling assumption here;
# the report also shows how the decision changes for other cost ratios).
#   actual approved, predicted rejected -> 1  (false positive: lost business)
#   actual rejected, predicted approved -> 5  (false negative: risky loan granted)
COST_FP = 1.0
COST_FN = 5.0

# Bayes-optimal decision threshold on P(rejected | x) that minimises expected cost:
# predict "rejected" iff  COST_FN * P(rej|x) > COST_FP * (1 - P(rej|x))
COST_THRESHOLD = COST_FP / (COST_FP + COST_FN)  # = 1/6

# Cross-validation protocol (shared by every model).
N_FOLDS = 5
N_REPEATS = 3

for _d in (RESULTS_DIR, FIGURES_DIR, TABLES_DIR):
    _d.mkdir(parents=True, exist_ok=True)
