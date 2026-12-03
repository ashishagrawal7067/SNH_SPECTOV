# TrustChain AI: self-auditing loan decision engine (SNH-AI-05)

It decides APPROVE, REJECT or HUMAN_REVIEW, shows why, says how far to trust the
decision, and learns when the result comes in.

## Run it

Open a terminal in this folder.

```powershell
python -m pip install -r requirements.txt
```

```powershell
python data.py
```

```powershell
python -m streamlit run app.py
```

Other commands: `python run_demo.py` (everything in the terminal) and
`python test_trustchain.py` (checks, takes a minute or two).

## Using the Kaggle data (optional)

Download `cs-training.csv` from the "Give Me Some Credit" competition after
reading its rules, then:

```powershell
python prepare_kaggle.py "$HOME\Downloads\cs-training.csv"
```

The app then uses the `real` folder automatically. Rename that folder to go back.
This path has only been tested with a random stand-in file, not the real download.
Check the results and the limits in `settings.py` before presenting them.

## How it works

`evidence -> conflicts and gaps -> risk model -> policy rules -> decision -> audit trail -> outcome -> learning`

| Requirement | Where |
|---|---|
| Evidence and source provenance | `evidence.py` |
| Conflicting and missing information | `evidence.py`, `decision.py` |
| Confidence | `decision.py` |
| Machine-readable decision trace | `decision.py`, saved by `database.py` |
| Evidence graph and reasoning | `explain.py` |
| Predicted against actual, error cause | `feedback.py` |
| Updating future confidence | `feedback.py` (source trust, recalibration) |
| Dashboard | `app.py` |
| Settings and limits | `settings.py` |

**Risk** is the calibrated chance of not repaying. **Confidence** is our own score:
model certainty x source trust x completeness x agreement. It is not a probability.

## Results on the simulated data

| Measure | Value |
|---|---|
| AUC, Logistic Regression with repayment burden | 0.793 (0.783 without it) |
| AUC, Random Forest (comparison) | 0.782 |
| Brier score (always guessing the average: 0.157) | 0.126 |
| Decisions on 1500 unseen applications | 795 approve, 595 human review, 110 reject |
| Default rate: approved / review / rejected | 9.4% / 25.2% / 60.9% |
| Automatic decisions that were correct | 87.0% |

"Correct" means an approved person repaid, or a rejected person would not have.

## Evaluation

Run `python analysis.py` or open tab 4 in the app. On simulated data:

- Of 313 unseen applicants who overstated income, a form-only model approved 90.1%.
  TrustChain approved 8.6% and sent 88.5% to a human. This relies on having a second source.
- Approval rates by age group: 54% (18-30), 56% (31-45), 49% (46+). Actual default
  rates also differ, so this is a first look and not a fairness test.

## Limits

- The default data is invented, so these results say nothing about real borrowers.
- We assume results are learned for every application, including rejected ones.
  A real lender never sees this.
- Source checks assume a later verification reveals the true values.
- About 4 in 10 applications go to a human. Change the limits in `settings.py`.
- Fairness has only had a basic age-group comparison. Age is used by the model, and real lending rules
  may restrict that.
- This is a demonstration, not a system for real lending.
