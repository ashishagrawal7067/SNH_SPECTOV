"""Run the whole system in the terminal and print the results."""
import json
import tempfile
from pathlib import Path

import model
from decision import Engine
from evidence import trust
from feedback import recalibrate, simulate, summary

# A temporary database, so the dashboard's history is not touched
engine = Engine(db_path=Path(tempfile.mkdtemp()) / "demo.db")

print("=== Model quality on unseen applications ===")
_, calibration = engine.calibration()
for name, value in model.report(engine.model, calibration, engine.train, engine.unseen).items():
    print(f"{name:45s} {value:.3f}")

example = next(i for i in engine.unseen["application_id"]
               if engine.decide(i, save=False)["conflicts"])
print("\n=== Audit trail of one conflicting application ===")
print(json.dumps(engine.decide(example, save=False), indent=2))

before = trust(engine.db, "application_form", "income")
count = simulate(engine, len(engine.unseen))
version = recalibrate(engine)
results = summary(engine)

print(f"\n=== After {count} decisions and their results ===")
print(results["decision"].value_counts().to_string())
print("\nDefault rate within each decision:")
print(results.groupby("decision")["defaulted"].mean().round(3).to_string())
decided = results.dropna(subset=["correct"])
print(f"\nAutomatic decisions that were correct: {decided['correct'].mean():.1%}")
print("\nCauses of wrong decisions:")
print(results["cause"].dropna().str.split(":").str[0].value_counts().to_string())
print(f"\nTrust in form income:  {before:.2f} -> "
      f"{trust(engine.db, 'application_form', 'income'):.2f}")
print(f"Trust in bank income:  {trust(engine.db, 'bank_statement', 'income'):.2f}")
print(f"New model version:     {version}")
engine.db.close()
