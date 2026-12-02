"""Turn Kaggle's "Give Me Some Credit" file into TrustChain data.

Usage:  python prepare_kaggle.py path/to/cs-training.csv [output_folder]

Makes:
  truth.csv    - real columns, real result, and the values we treat as true
  evidence.csv - one row per fact, with source, date and whether it is simulated

IMPORTANT: simulated columns have no real link to repayment. Train the model only
on rows where simulated == False. Use simulated facts for checks, rules and demo.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SAMPLE = 20000                      # rows to keep, so everything runs quickly
rng = np.random.default_rng(42)

if len(sys.argv) < 2:
    sys.exit("Give the path to cs-training.csv")
source_file = Path(sys.argv[1])
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).parent / "real"
out.mkdir(parents=True, exist_ok=True)

# ---- 1. Load the real data and give columns short names ----
names = {
    "SeriousDlqin2yrs": "defaulted",
    "age": "age",
    "MonthlyIncome": "income",
    "DebtRatio": "debt_ratio",
    "RevolvingUtilizationOfUnsecuredLines": "credit_utilisation",
    "NumberOfTime30-59DaysPastDueNotWorse": "late_30_59",
    "NumberOfTime60-89DaysPastDueNotWorse": "late_60_89",
    "NumberOfTimes90DaysLate": "late_90",
    "NumberOfOpenCreditLinesAndLoans": "open_credit_lines",
    "NumberRealEstateLoansOrLines": "real_estate_loans",
    "NumberOfDependents": "dependents",
}
raw = pd.read_csv(source_file)
absent = [column for column in names if column not in raw.columns]
if absent:
    sys.exit(f"These columns are not in the file: {absent}")

data = raw[list(names)].rename(columns=names)
data = data.sample(min(SAMPLE, len(data)), random_state=42).reset_index(drop=True)
data.insert(0, "application_id", np.arange(1, len(data) + 1))
n = len(data)

# ---- 2. Clean values that cannot be right ----
data["age"] = data["age"].where(data["age"] >= 18)
for column in ["late_30_59", "late_60_89", "late_90"]:
    data[column] = data[column].where(data[column] < 90)       # 96 and 98 are codes
# Without a positive income, a debt-to-income ratio has no meaning
data["debt_ratio"] = data["debt_ratio"].where(data["income"] > 0)

# ---- 3. Create the columns the dataset does not have ----
# None of these use "defaulted", so they cannot leak the answer.
known_income = data["income"].where(data["income"] > 0)
usual_income = known_income.median()

data["loan_amount"] = (known_income.fillna(usual_income)
                       * rng.uniform(3, 18, n)).round(-2)
data["years_employed"] = np.minimum(
    rng.exponential(5, n), (data["age"].fillna(40) - 18).clip(lower=0)).round(1)

# Two sources for income. The real value is treated as the truth.
inflated = rng.random(n) < 0.20
data["income_form"] = (known_income * np.where(inflated, rng.uniform(1.2, 1.6, n), 1.0)).round()
data["income_bank"] = (known_income * rng.normal(1.0, 0.03, n)).round()
data["income_was_inflated"] = inflated & known_income.notna()

# ---- 4. Build the evidence table ----
def report(field, column, source, date, simulated):
    values = data[column].copy()
    if simulated:                                   # remove some simulated facts
        values = values.mask(rng.random(n) < 0.08)
    return pd.DataFrame({
        "application_id": data["application_id"], "field": field, "value": values,
        "source": source, "date": date, "simulated": simulated,
    })

parts = [
    report("income", "income_form", "application_form", "2026-11-20", True),
    report("income", "income_bank", "bank_statement", "2026-11-15", True),
    report("loan_amount", "loan_amount", "application_form", "2026-11-20", True),
    report("years_employed", "years_employed", "application_form", "2026-11-20", True),
    report("age", "age", "application_form", "2026-11-20", False),
    report("dependents", "dependents", "application_form", "2026-11-20", False),
]
for field in ["debt_ratio", "credit_utilisation", "late_30_59", "late_60_89",
              "late_90", "open_credit_lines", "real_estate_loans"]:
    parts.append(report(field, field, "credit_bureau", "2026-11-01", False))

# Source names and dates are assigned by us for every row
evidence = (pd.concat(parts, ignore_index=True)
            .dropna(subset=["value"])
            .sort_values(["application_id", "field"]))

data.drop(columns=["income_form", "income_bank"]).to_csv(out / "truth.csv", index=False)
evidence.to_csv(out / "evidence.csv", index=False)

print(f"Applications:   {n}")
print(f"Evidence rows:  {len(evidence)}")
print(f"Did not repay:  {data['defaulted'].mean():.1%}")
print(f"Income unknown: {known_income.isna().mean():.1%}")
print(f"Saved to:       {out}")
