"""Default-risk model: Logistic Regression plus a calibration step.

Logistic Regression is used because each feature's push on the decision can be
read exactly from its weights.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

import settings


class RiskModel:
    def fit(self, history):
        """history: past applications with verified values and results."""
        table = history[settings.FEATURES]
        # Limits and typical values come from training data only
        self.low, self.high = table.quantile(0.01), table.quantile(0.99)
        self.median = table.median()
        self.samples = table.quantile([0.1, 0.5, 0.9])   # used to test missing facts
        self.scaler = StandardScaler().fit(self._clean(table))
        self.model = LogisticRegression(max_iter=2000)
        self.model.fit(self.scaler.transform(self._clean(table)), history["defaulted"])
        return self

    def _clean(self, table):
        """Trim extreme values and fill gaps with the typical value."""
        return table.clip(self.low, self.high, axis=1).fillna(self.median)

    def _scaled(self, table):
        return self.scaler.transform(self._clean(table[settings.FEATURES]))

    def raw_score(self, table):
        """Log-odds before calibration."""
        return self.model.decision_function(self._scaled(table))

    def risk(self, table, calibration):
        slope, intercept = calibration
        return 1 / (1 + np.exp(-(slope * self.raw_score(table) + intercept)))

    def risk_one(self, values, calibration):
        row = pd.DataFrame([values]).reindex(columns=settings.FEATURES).astype(float)
        return float(self.risk(row, calibration)[0])

    def contributions(self, values, calibration):
        """How much each known fact pushes risk up (+) or down (-)."""
        row = pd.DataFrame([values]).reindex(columns=settings.FEATURES).astype(float)
        push = self.model.coef_[0] * self._scaled(row)[0] * calibration[0]
        return {name: float(p) for name, p in zip(settings.FEATURES, push)
                if name in values}

    def fit_calibration(self, table, results):
        """Platt scaling: adjust scores so that 20% risk means about 20 in 100."""
        scores = self.raw_score(table).reshape(-1, 1)
        fitted = LogisticRegression(C=1e6, max_iter=2000).fit(scores, results)
        return float(fitted.coef_[0][0]), float(fitted.intercept_[0])


def split(truth):
    """50% to train, 20% to calibrate, 30% unseen 'new applications'."""
    shuffled = truth.sample(frac=1, random_state=7)
    a, b = int(0.5 * len(truth)), int(0.7 * len(truth))
    return shuffled.iloc[:a], shuffled.iloc[a:b], shuffled.iloc[b:]


def report(model, calibration, train, unseen):
    """Scores on applications the model never saw, with a Random Forest to compare."""
    risk = model.risk(unseen, calibration)
    forest = RandomForestClassifier(n_estimators=200, min_samples_leaf=25, random_state=0)
    forest.fit(model._clean(train[settings.FEATURES]), train["defaulted"])
    forest_risk = forest.predict_proba(model._clean(unseen[settings.FEATURES]))[:, 1]
    rate = train["defaulted"].mean()
    return {
        "AUC (Logistic Regression)": roc_auc_score(unseen["defaulted"], risk),
        "AUC (Random Forest)": roc_auc_score(unseen["defaulted"], forest_risk),
        "Brier score, lower is better": brier_score_loss(unseen["defaulted"], risk),
        "Brier score of always guessing the average": brier_score_loss(
            unseen["defaulted"], np.full(len(unseen), rate)),
        "Default rate": float(unseen["defaulted"].mean()),
    }
