"""Loading and preprocessing of the Loan Prediction dataset.

614 loan applications of a housing-finance company, 11 easy-to-read attributes
(gender, marital status, dependents, education, self-employment, applicant and
co-applicant income, loan amount, loan term, credit history, property area) and
the bank's decision (approved / rejected). 134 applications have at least one
missing attribute: the data are used *as they are*, without dropping rows.

Two views of the same applicants are produced:

* a **discrete view** for the Bayesian networks: every attribute becomes a
  categorical variable with a fixed, readable set of states; missing values stay
  missing and are marginalised out by inference;
* a **numeric view** for the neural network / logistic regression: incomes and
  loan amount are log-transformed and standardised, categorical attributes are
  one-hot encoded, and missing values are imputed (inside a scikit-learn pipeline,
  so every statistic is learned on the training fold only).
"""

from __future__ import annotations

import urllib.request

import numpy as np
import pandas as pd

from .config import DATA_DIR, DATA_FILE, DATA_URL, NEG_LABEL, POS_LABEL, TARGET

# --------------------------------------------------------------------------
# Attribute dictionary: original column -> short name, with readable states.
# --------------------------------------------------------------------------
RENAME = {
    "Gender": "gender", "Married": "married", "Dependents": "dependents",
    "Education": "education", "Self_Employed": "self_employed",
    "ApplicantIncome": "applicant_income", "CoapplicantIncome": "coapplicant_income",
    "LoanAmount": "loan_amount", "Loan_Amount_Term": "loan_term",
    "Credit_History": "credit_history", "Property_Area": "property_area",
}
COLUMNS = list(RENAME.values())

CATEGORIES = {
    "gender": ["male", "female"],
    "married": ["no", "yes"],
    "dependents": ["0", "1", "2", "3+"],
    "education": ["graduate", "not_graduate"],
    "self_employed": ["no", "yes"],
    "credit_history": ["good", "poor"],
    "property_area": ["urban", "semiurban", "rural"],
}
CREDIT_HISTORY_CODES = {1.0: "good", 0.0: "poor"}  # 1 = meets the bank's guidelines

# Numeric attributes (discretised for the BN). Incomes are monthly, loan amount is
# in thousands, the term is in months.
NUMERIC = ["applicant_income", "coapplicant_income", "loan_amount", "loan_term"]
LOG_NUMERIC = ["applicant_income", "coapplicant_income", "loan_amount"]  # skewed
CATEGORICAL = [c for c in COLUMNS if c not in NUMERIC]
FEATURES = list(COLUMNS)

# Fixed, label-free cut points for the BN discretisation: round values close to
# the quartiles of each marginal distribution, so every bin is well populated and
# each state stays human-readable (e.g. "loan amount 101-130 thousand").
BINS = {
    "applicant_income": ([-np.inf, 3000, 4000, 6000, np.inf],
                         ["<=3000", "3001-4000", "4001-6000", ">6000"]),
    "coapplicant_income": ([-np.inf, 0, 1500, 2500, np.inf],
                           ["none", "1-1500", "1501-2500", ">2500"]),
    "loan_amount": ([-np.inf, 100, 130, 170, np.inf],
                    ["<=100", "101-130", "131-170", ">170"]),
    # 83% of the loans run 360 months (30 years): shorter / standard / longer
    "loan_term": ([-np.inf, 359, 360, np.inf], ["<30y", "30y", ">30y"]),
}

PRETTY = {
    "gender": "Gender", "married": "Married", "dependents": "Dependents",
    "education": "Education", "self_employed": "Self-employed",
    "applicant_income": "Applicant income", "coapplicant_income": "Co-applicant income",
    "loan_amount": "Loan amount", "loan_term": "Loan term",
    "credit_history": "Credit history", "property_area": "Property area",
    TARGET: "Decision",
}


def download(force: bool = False) -> None:
    """Download the dataset from a public mirror if it is not present."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / DATA_FILE
    if force or not path.exists():
        print(f"Downloading dataset from {DATA_URL} ...")
        urllib.request.urlretrieve(DATA_URL, path)


def load_raw() -> tuple[pd.DataFrame, np.ndarray]:
    """Return ``(X, y)``: the 11 attributes with readable labels and y (1 = rejected).

    Missing values are kept as NaN.
    """
    download()
    df = pd.read_csv(DATA_DIR / DATA_FILE).drop(columns="Loan_ID").rename(columns=RENAME)
    y = (df.pop("Loan_Status").to_numpy() == "N").astype(int)
    df["credit_history"] = df["credit_history"].map(CREDIT_HISTORY_CODES)
    for col in CATEGORICAL:
        if col != "credit_history":
            df[col] = df[col].map(
                lambda v: v if pd.isna(v) else str(v).strip().lower().replace(" ", "_"))
        df[col] = df[col].astype(object).where(df[col].notna(), np.nan)
        bad = set(df[col].dropna()) - set(CATEGORIES[col])
        assert not bad, f"unknown categories in {col}: {bad}"
    for col in NUMERIC:
        df[col] = df[col].astype(float)
    return df[COLUMNS], y


def state_names() -> dict[str, list[str]]:
    """All possible states of every BN variable (fixed a priori, not from data)."""
    names: dict[str, list[str]] = {}
    for col in COLUMNS:
        names[col] = list(BINS[col][1]) if col in BINS else list(CATEGORIES[col])
    names[TARGET] = [NEG_LABEL, POS_LABEL]
    return names


def discretize(X: pd.DataFrame, y: np.ndarray | None = None) -> pd.DataFrame:
    """Map the raw attributes to the discrete BN view (strings, NaN kept as NaN)."""
    out = pd.DataFrame(index=X.index)
    for col in COLUMNS:
        if col in BINS:
            edges, labels = BINS[col]
            out[col] = pd.cut(X[col].astype(float), bins=edges, labels=labels).astype(object)
        else:
            out[col] = X[col].astype(object)
    out = out.astype(object).where(out.notna(), np.nan)
    if y is not None:
        out[TARGET] = np.where(np.asarray(y) == 1, POS_LABEL, NEG_LABEL)
    return out


def make_numeric_preprocessor():
    """Imputation + log + standardisation (numeric), imputation + one-hot (categorical).

    The dataset has genuinely missing values, so the imputers are always active:
    numeric gaps get the training median, categorical gaps the training mode (the
    usual practice for models that cannot marginalise).
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

    logn = Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("log", FunctionTransformer(np.log1p)),
                     ("scale", StandardScaler())])
    num = Pipeline([("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    other_num = [c for c in NUMERIC if c not in LOG_NUMERIC]
    return ColumnTransformer([("lognum", logn, LOG_NUMERIC), ("num", num, other_num),
                              ("cat", cat, CATEGORICAL)])
