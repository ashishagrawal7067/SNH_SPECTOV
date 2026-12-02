"""Create fake loan applications for TrustChain.

Makes two files next to this script:
  truth.csv    - the real values and the real result (the system must NOT read this
                 when deciding; we use it to check mistakes)
  evidence.csv - what the system sees: one row per fact, with its source and date
"""
from pathlib import Path

import numpy as np
import pandas as pd

N = 5000                            # number of applications
rng = np.random.default_rng(42)     # fixed seed: same data on every run
folder = Path(__file__).parent

# ---- 1. The real facts about each person ----
truth = pd.DataFrame({
    "application_id": np.arange(1, N + 1),
    "age": rng.integers(21, 61, N),
    "income": rng.lognormal(np.log(55000), 0.4, N).round(-2),    # per month
    "loan_amount": rng.uniform(50000, 1000000, N).round(-3),
    "credit_score": rng.normal(690, 70, N).clip(300, 900).round(),
})
truth["monthly_payments"] = (truth["income"] * rng.uniform(0, 0.45, N)).round(-2)
truth["years_employed"] = np.minimum(rng.exponential(5, N), truth["age"] - 20).round(1)

# ---- 2. The real result ----
# Share of income spent on old payments plus the new loan (paid over 36 months)
burden = (truth["monthly_payments"] + truth["loan_amount"] / 36) / truth["income"]

# A higher score means more likely to NOT repay
score = (-2.0
         + 3.5 * (burden - 0.5)
         - 0.012 * (truth["credit_score"] - 690)
         - 0.12 * (truth["years_employed"] - 5))
chance_of_default = 1 / (1 + np.exp(-score))                     # turn into 0..1
truth["defaulted"] = (rng.random(N) < chance_of_default).astype(int)  # 1 = did not repay

# ---- 3. What each source reports ----
def report(field, source, values, date):
    """Make one evidence row per application."""
    return pd.DataFrame({
        "application_id": truth["application_id"],
        "field": field,
        "value": values,
        "source": source,
        "date": date,
    })

# Deliberate problem: 20% of people overstate income on the form by 20-60%
inflated = rng.random(N) < 0.20
form_income = np.where(inflated, truth["income"] * rng.uniform(1.2, 1.6, N), truth["income"])

# The bank statement is close to the truth, with small differences
bank_income = truth["income"] * rng.normal(1.0, 0.03, N)

evidence = pd.concat([
    report("age", "application_form", truth["age"], "2026-11-20"),
    report("income", "application_form", form_income.round(-2), "2026-11-20"),
    report("income", "bank_statement", bank_income.round(-2), "2026-11-15"),
    report("loan_amount", "application_form", truth["loan_amount"], "2026-11-20"),
    report("years_employed", "application_form", truth["years_employed"], "2026-11-20"),
    report("credit_score", "credit_bureau", truth["credit_score"], "2026-11-01"),
    report("monthly_payments", "credit_bureau", truth["monthly_payments"], "2026-11-01"),
], ignore_index=True)

# Deliberate problem: some facts are missing (we simply drop those rows)
can_go_missing = (
    evidence["field"].isin(["years_employed", "credit_score"])
    | (evidence["source"] == "bank_statement")
)
missing = can_go_missing & (rng.random(len(evidence)) < 0.08)
evidence = evidence[~missing].sort_values(["application_id", "field"])

# ---- 4. Save and summarise ----
truth.to_csv(folder / "truth.csv", index=False)
evidence.to_csv(folder / "evidence.csv", index=False)

incomes = evidence[evidence["field"] == "income"].pivot(
    index="application_id", columns="source", values="value").dropna()
gap = (incomes["application_form"] - incomes["bank_statement"]).abs() / incomes["bank_statement"]

print(f"Applications:            {N}")
print(f"Evidence rows:           {len(evidence)}")
print(f"Did not repay:           {truth['defaulted'].mean():.1%}")
print(f"Facts removed:           {missing.sum()}")
print(f"Income conflicts (>15%): {(gap > 0.15).mean():.1%}")
print("\nEvidence for application 1:")
print(evidence[evidence["application_id"] == 1].to_string(index=False))
