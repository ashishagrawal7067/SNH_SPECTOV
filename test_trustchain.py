"""Checks that the main promises of the system hold.  Run: python test_trustchain.py"""
import tempfile
import unittest
from pathlib import Path

import settings
from analysis import audit_value, decide_all
from decision import Engine
from evidence import trust
from explain import evidence_graph, to_dot
from feedback import recalibrate, record_outcome, simulate


class TrustChainTests(unittest.TestCase):
    def setUp(self):
        self.engine = Engine(db_path=Path(tempfile.mkdtemp()) / "test.db")
        # An application that has every expected fact
        for i in self.engine.unseen["application_id"]:
            if not self.engine.decide(i, save=False)["missing"]:
                self.id = int(i)
                break
        # Make both income sources agree, so each test starts clean
        true_income = float(self.engine.truth.loc[self.id, "income"])
        self.facts = [dict(f, value=true_income) if f["field"] == "income" else dict(f)
                      for f in self.engine.facts[self.id]]

    def tearDown(self):
        self.engine.db.close()

    def decide(self, facts):
        return self.engine.decide(self.id, facts=facts, save=False)

    def test_conflict_goes_to_a_human_and_lowers_confidence(self):
        changed = [dict(f, value=f["value"] * 1.5)
                   if (f["field"], f["source"]) == ("income", "application_form") else f
                   for f in self.facts]
        clean, conflict = self.decide(self.facts), self.decide(changed)
        self.assertTrue(conflict["conflicts"])
        self.assertLess(conflict["confidence"], clean["confidence"])
        self.assertNotEqual(conflict["decision"], "APPROVE")

    def test_missing_income_is_reported_and_not_approved(self):
        result = self.decide([f for f in self.facts if f["field"] != "income"])
        self.assertIn("income", result["missing"])
        self.assertNotEqual(result["decision"], "APPROVE")

    def test_underage_is_rejected(self):
        changed = [dict(f, value=16) if f["field"] == "age" else f for f in self.facts]
        self.assertEqual(self.decide(changed)["decision"], "REJECT")

    def test_graph_can_be_drawn(self):
        self.assertIn("digraph", to_dot(evidence_graph(self.decide(self.facts))))

    def test_outcome_is_recorded_once(self):
        trace = self.engine.decide(self.id)
        first = record_outcome(self.engine, trace["decision_id"])
        checks = self.engine.db.rows("SELECT SUM(checked) AS n FROM source_checks")
        second = record_outcome(self.engine, trace["decision_id"])
        self.assertEqual(first["defaulted"], second["defaulted"])
        self.assertEqual(checks, self.engine.db.rows(
            "SELECT SUM(checked) AS n FROM source_checks"))

    def test_feedback_lowers_trust_in_inflated_source(self):
        simulate(self.engine, 300)
        self.assertLess(trust(self.engine.db, "application_form", "income"),
                        trust(self.engine.db, "bank_statement", "income"))
        self.assertEqual(recalibrate(self.engine), 2)
        self.assertIsNone(recalibrate(self.engine))     # nothing new to learn

    def test_auditing_approves_fewer_overstated_incomes(self):
        table, count = audit_value(self.engine, decide_all(self.engine))
        self.assertGreater(count, 0)
        approved = table.reindex(["APPROVE"]).fillna(0).loc["APPROVE"]
        self.assertLess(approved["TrustChain"], approved["form-only model"])

    def test_model_does_not_use_the_answer(self):
        self.assertNotIn("defaulted", settings.FEATURES)
        self.assertNotIn("income_was_inflated", settings.FEATURES)


if __name__ == "__main__":
    unittest.main()
