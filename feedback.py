"""Learn from results: check sources, find the cause of errors, recalibrate.

Simulation assumption: we learn the result and the verified facts of every
application, including rejected ones. A real lender never sees whether a
rejected person would have repaid.
"""
import json

import pandas as pd

import settings
from evidence import gap


def actual(engine, application_id):
    """Verified facts and result (only available AFTER the decision)."""
    return engine.truth.loc[application_id]


def check_sources(engine, application_id):
    """Compare what each source said with the verified value."""
    true = actual(engine, application_id)
    for fact in engine.facts.get(application_id, []):
        field = fact["field"]
        if field not in true or pd.isna(true[field]):
            continue
        right = int(gap(fact["value"], true[field]) <= settings.CONFLICT_GAP)
        engine.db.run(
            "INSERT INTO source_checks VALUES (?,?,1,?) ON CONFLICT(source, field) "
            "DO UPDATE SET checked = checked + 1, correct = correct + ?",
            (fact["source"], field, right, right))


def find_cause(engine, trace):
    """Why was a wrong decision wrong?"""
    true = actual(engine, trace["application_id"])
    bad = [f["field"] for f in trace["evidence_used"]
           if f["field"] in true and not pd.isna(true[f["field"]])
           and gap(f["value"], true[f["field"]]) > settings.CONFLICT_GAP]
    if bad:
        return "Bad source: " + ", ".join(bad)

    filled = {f["field"]: f["value"] for f in trace["evidence_used"]}
    added = [f for f in trace["missing"] if f in true and not pd.isna(true[f])]
    if added:
        filled.update({f: float(true[f]) for f in added})
        _, calibration = engine.calibration()
        if engine.band(engine.model.risk_one(filled, calibration)) != trace["risk_band"]:
            return "Missing data: " + ", ".join(added)

    if trace["decision"] == "REJECT" and trace["rules_triggered"]:
        return "Policy rule rejected someone who would have repaid"
    # One case cannot separate these two; look at groups for that
    return "Model error or chance"


def record_outcome(engine, decision_id):
    """Compare the decision with what happened and save the lesson."""
    done = engine.db.rows("SELECT * FROM outcomes WHERE decision_id=?", (decision_id,))
    if done:
        return done[0]
    row = engine.db.rows("SELECT trace FROM decisions WHERE decision_id=?", (decision_id,))[0]
    trace = json.loads(row["trace"])
    defaulted = int(actual(engine, trace["application_id"])["defaulted"])

    correct, cause = None, None
    if trace["decision"] != "HUMAN_REVIEW":      # a referral is not right or wrong
        correct = int((trace["decision"] == "REJECT") == bool(defaulted))
        if not correct:
            cause = find_cause(engine, trace)
    engine.db.run("INSERT INTO outcomes VALUES (?,?,?,?)",
                  (decision_id, defaulted, correct, cause))

    # Check each application's sources only once, however often it was decided
    seen = engine.db.rows(
        "SELECT COUNT(*) AS n FROM outcomes JOIN decisions USING (decision_id) "
        "WHERE application_id=?", (trace["application_id"],))[0]["n"]
    if seen == 1:
        check_sources(engine, trace["application_id"])
    return {"decision_id": decision_id, "defaulted": defaulted,
            "correct": correct, "cause": cause}


def recalibrate(engine, minimum=100):
    """Refit the calibration using old calibration data plus new results.

    Returns the new version number, or None if there are too few new results.
    """
    rows = engine.db.rows(
        "SELECT DISTINCT application_id, defaulted FROM outcomes "
        "JOIN decisions USING (decision_id)")
    used = engine.db.rows("SELECT MAX(outcomes_used) AS n FROM model_versions")[0]["n"]
    if len(rows) - used < minimum:
        return None
    new = engine.truth.loc[[r["application_id"] for r in rows]]
    table = pd.concat([engine.calib, new])
    slope, intercept = engine.model.fit_calibration(table, table["defaulted"])
    version = engine.calibration()[0] + 1
    engine.db.run("INSERT INTO model_versions VALUES (?,?,?,?)",
                  (version, slope, intercept, len(rows)))
    return version


def simulate(engine, count=500):
    """Decide a batch of unseen applications, then reveal their results."""
    done = {r["application_id"] for r in engine.db.rows("SELECT application_id FROM decisions")}
    batch = [i for i in engine.unseen["application_id"] if i not in done][:count]
    for application_id in batch:
        trace = engine.decide(application_id)
        record_outcome(engine, trace["decision_id"])
    return len(batch)


def summary(engine):
    rows = engine.db.rows(
        "SELECT decision, risk, defaulted, correct, cause FROM decisions "
        "JOIN outcomes USING (decision_id)")
    return pd.DataFrame(rows, columns=["decision", "risk", "defaulted", "correct", "cause"])
