"""All the numbers you might want to change, in one place."""
from pathlib import Path

FOLDER = Path(__file__).parent

# Use the Kaggle data if prepare_kaggle.py has been run, else the simulated data
DATA_DIR = FOLDER / "real" if (FOLDER / "real" / "truth.csv").exists() else FOLDER
IS_REAL = DATA_DIR.name == "real"

# Columns the model learns from
if IS_REAL:   # only columns that really come from Kaggle
    FEATURES = ["age", "dependents", "income", "debt_ratio", "credit_utilisation",
                "late_30_59", "late_60_89", "late_90", "open_credit_lines",
                "real_estate_loans"]
else:
    FEATURES = ["age", "income", "loan_amount", "credit_score",
                "monthly_payments", "years_employed"]

# Facts every application should have (loan_amount is needed by the policy rule)
EXPECTED = FEATURES + (["loan_amount"] if "loan_amount" not in FEATURES else [])

# Policy limits. Real data has far fewer defaulters, so its limits are lower.
APPROVE_BELOW = 0.07 if IS_REAL else 0.20     # risk below this: approve
REJECT_ABOVE = 0.25 if IS_REAL else 0.50      # risk above this: reject
MAX_BURDEN = 1.0 if IS_REAL else 0.9          # share of income going to loans
# With Kaggle data the loan amount is invented, so it must not reject anyone by itself
BURDEN_ACTION = "HUMAN_REVIEW" if IS_REAL else "REJECT"
MIN_AGE = 18
LOAN_MONTHS = 36
MIN_CONFIDENCE = 0.50
CONFLICT_GAP = 0.15                           # sources differ by more than 15%

# How much we trust each source before seeing any results (0 to 1)
START_TRUST = {"application_form": 0.70, "bank_statement": 0.90, "credit_bureau": 0.85}
PRIOR_WEIGHT = 20                             # the start value counts as 20 checks
