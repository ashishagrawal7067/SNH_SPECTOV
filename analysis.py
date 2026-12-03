"""Evaluation: does auditing help, which limits to choose, and is it even-handed?

Run:  python analysis.py
"""
import tempfile
from pathlib import Path

import pandas as pd

import settings
from decision import Engine
from evidence import gap, resolve


def limit_sweep(engine):
    """Effect of different risk limits, measured on the CALIBRATION applications.

    Uses the model's risk only (verified facts, no evidence rules), so that the
    unseen applications stay untouched for the final test.
    """
    _, calibration = engine.calibration()
    risk = engine.model.risk(engine.calib, calibration)
    result = engine.calib["defaulted"].to_numpy()
    rows = []
    for approve, reject in [(0.10, 0.40), (0.15, 0.45), (0.20, 0.50),
                            (0.25, 0.55), (0.30, 0.50)]:
        yes, no = risk < approve, risk > reject
        rows.append({
            "approve below": approve, "reject above": reject,
            "decided automatically": (yes | no).mean(),
            "default rate of approved": result[yes].mean() if yes.any() else None,
            "default rate of rejected": result[no].mean() if no.any() else None})
    return pd.DataFrame(rows)


def decide_all(engine):
    """TrustChain's decision for every unseen application (not saved)."""
    rows = []
    for application_id in engine.unseen["application_id"]:
        trace = engine.decide(application_id, save=False)
        true = engine.truth.loc[application_id]
        rows.append({"application_id": application_id, "decision": trace["decision"],
                     "age": true["age"], "defaulted": true["defaulted"]})
    return pd.DataFrame(rows)


def audit_value(engine, decisions):
    """Applicants who overstated income: form-only model against TrustChain."""
    _, calibration = engine.calibration()
    naive, audited = [], []
    for row in decisions.itertuples():
        facts = engine.facts[row.application_id]
        form = {f["field"]: f["value"] for f in facts if f["source"] == "application_form"}
        true_income = engine.truth.loc[row.application_id, "income"]
        if pd.isna(true_income) or "income" not in form:
            continue
        if form["income"] <= true_income or gap(form["income"], true_income) <= settings.CONFLICT_GAP:
            continue
        # Naive system: believes the form, has no conflict check and no rules
        values, *_ = resolve(engine.db, [f for f in facts
                                         if not (f["field"] == "income"
                                                 and f["source"] != "application_form")])
        naive.append(engine.band(engine.model.risk_one(values, calibration)))
        audited.append(row.decision)
    table = pd.DataFrame({
        "form-only model": pd.Series(naive).value_counts(normalize=True),
        "TrustChain": pd.Series(audited).value_counts(normalize=True)}).fillna(0)
    return table, len(naive)


def fairness_by_age(decisions):
    """Compare outcomes between age groups. Differences are a prompt to investigate."""
    groups = pd.cut(decisions["age"], [17, 30, 45, 120], labels=["18-30", "31-45", "46+"])
    rows = []
    for name, part in decisions.groupby(groups, observed=True):
        repaid = part[part["defaulted"] == 0]
        rows.append({
            "age group": name, "applications": len(part),
            "actual default rate": part["defaulted"].mean(),
            "approved": (part["decision"] == "APPROVE").mean(),
            "sent to human": (part["decision"] == "HUMAN_REVIEW").mean(),
            "good payers rejected": (repaid["decision"] == "REJECT").mean()})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    engine = Engine(db_path=Path(tempfile.mkdtemp()) / "analysis.db")
    print("=== Choosing limits (calibration applications) ===")
    print(limit_sweep(engine).round(3).to_string(index=False))
    decisions = decide_all(engine)
    table, count = audit_value(engine, decisions)
    print(f"\n=== {count} unseen applicants who overstated income ===")
    print(table.round(3).to_string())
    print("\n=== Age groups (unseen applications) ===")
    print(fairness_by_age(decisions).round(3).to_string(index=False))
    engine.db.close()
