"""The decision engine: evidence -> risk -> rules -> decision -> audit trace."""
import pandas as pd

import settings
from database import Database
from evidence import resolve
from explain import label, sentences
from model import RiskModel, split


class Engine:
    def __init__(self, db_path=None, data_dir=None):
        data_dir = data_dir or settings.DATA_DIR
        if not (data_dir / "truth.csv").exists():
            raise FileNotFoundError("No data found. Run: python data.py")
        truth = pd.read_csv(data_dir / "truth.csv")
        evidence = pd.read_csv(data_dir / "evidence.csv")
        self.truth = truth.set_index("application_id", drop=False)
        self.facts = {key: group[["field", "value", "source", "date"]].to_dict("records")
                      for key, group in evidence.groupby("application_id")}
        self.train, self.calib, self.unseen = split(truth)
        self.model = RiskModel().fit(self.train)
        self.db = Database(db_path or data_dir / "trustchain.db")
        if not self.db.rows("SELECT 1 FROM model_versions"):
            slope, intercept = self.model.fit_calibration(self.calib, self.calib["defaulted"])
            self.db.run("INSERT INTO model_versions VALUES (1,?,?,0)", (slope, intercept))

    def calibration(self):
        """(version number, (slope, intercept)) of the newest model version."""
        row = self.db.rows("SELECT * FROM model_versions ORDER BY version DESC LIMIT 1")[0]
        return row["version"], (row["slope"], row["intercept"])

    def band(self, risk):
        if risk < settings.APPROVE_BELOW:
            return "APPROVE"
        return "REJECT" if risk > settings.REJECT_ABOVE else "HUMAN_REVIEW"

    def burden(self, values):
        """Share of monthly income that would go to loan payments, or None."""
        income, loan = values.get("income"), values.get("loan_amount")
        if not income or income <= 0 or loan is None:
            return None
        new = loan / settings.LOAN_MONTHS / income
        if "monthly_payments" in values:
            return values["monthly_payments"] / income + new
        if "debt_ratio" in values:
            return values["debt_ratio"] + new
        return None

    def important_missing(self, values, missing, calibration):
        """Missing facts whose possible values would change the decision."""
        important = []
        for field in missing:
            if field not in settings.FEATURES:
                important.append(field)          # needed by the policy rule
                continue
            outcomes = {self.band(self.model.risk_one(
                {**values, field: sample}, calibration))
                for sample in self.model.samples[field].dropna()}
            if len(outcomes) > 1:
                important.append(field)
        return important

    def decide(self, application_id, facts=None, save=True):
        """facts can be passed in to try 'what if' changes."""
        application_id = int(application_id)
        facts = self.facts.get(application_id, []) if facts is None else facts
        values, used, conflicts, missing = resolve(self.db, facts)
        version, calibration = self.calibration()
        risk = self.model.risk_one(values, calibration)
        important = self.important_missing(values, missing, calibration)

        # Confidence = our own score for how far to trust this decision
        parts = {
            "model_certainty": max(risk, 1 - risk),
            "source_trust": sum(f["trust"] for f in used) / len(used) if used else 0.0,
            "completeness": 1 - len(missing) / len(settings.EXPECTED),
            "agreement": max(0.0, 1 - 0.3 * len(conflicts)),
        }
        confidence = 1.0
        for part in parts.values():
            confidence *= part

        rules = []
        burden = self.burden(values)
        if "age" in values and values["age"] < settings.MIN_AGE:
            rules.append(("REJECT", "Applicant is under the minimum age"))
        if burden is not None and burden > settings.MAX_BURDEN:
            rules.append((settings.BURDEN_ACTION,
                          f"Loan payments would take {burden:.0%} of income"))
        for c in conflicts:
            rules.append(("HUMAN_REVIEW", f"Sources disagree on {label(c['field'])}"))
        if important:
            rules.append(("HUMAN_REVIEW", "Important facts missing: "
                          + ", ".join(map(label, important))))
        if burden is None:
            rules.append(("HUMAN_REVIEW", "Cannot check the repayment burden"))
        if confidence < settings.MIN_CONFIDENCE:
            rules.append(("HUMAN_REVIEW", f"Confidence is only {confidence:.0%}"))

        kinds = [kind for kind, _ in rules]
        if "REJECT" in kinds:                    # hard limits come first
            decision = "REJECT"
        elif "HUMAN_REVIEW" in kinds:            # then doubts about the evidence
            decision = "HUMAN_REVIEW"
        else:                                    # then the model's risk
            decision = self.band(risk)

        push = self.model.contributions(values, calibration)
        trace = {
            "application_id": application_id,
            "evidence_used": used,
            "conflicts": conflicts,
            "missing": missing,
            "important_missing": important,
            "risk": round(risk, 4),
            "confidence": round(confidence, 4),
            "confidence_parts": {k: round(v, 3) for k, v in parts.items()},
            "burden": None if burden is None else round(burden, 3),
            "reasoning": sentences(push),
            "contributions": {k: round(v, 3) for k, v in push.items()},
            "rules_triggered": [text for _, text in rules],
            "risk_band": self.band(risk),
            "decision": decision,
            "model_version": version,
        }
        if save:
            trace["decision_id"] = self.db.save_decision(trace)
        return trace
