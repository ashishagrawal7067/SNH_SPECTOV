"""TrustChain dashboard.  Run:  python -m streamlit run app.py"""
import json
import runpy

import pandas as pd
import streamlit as st

import analysis
import model
import settings
from decision import Engine
from evidence import trust
from explain import evidence_graph, label, to_dot
from feedback import recalibrate, record_outcome, simulate, summary

st.set_page_config(page_title="TrustChain AI", layout="wide")


@st.cache_resource
def load_engine():
    # On a fresh copy (for example a hosted app) create the simulated data first
    if not (settings.DATA_DIR / "truth.csv").exists():
        runpy.run_path(str(settings.FOLDER / "data.py"))
    return Engine()


@st.cache_data
def quality(version):
    engine = load_engine()
    _, calibration = engine.calibration()
    return model.report(engine.model, calibration, engine.train, engine.unseen)


try:
    engine = load_engine()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

st.title("TrustChain AI: self-auditing loan decisions")
source = ("Public Kaggle borrowers; loan details and source conflicts are simulated."
          if settings.IS_REAL else "All data on this screen is simulated.")
st.caption(f"{source} Model version {engine.calibration()[0]}.")

decide_tab, learn_tab, history_tab, evaluation_tab = st.tabs(
    ["1. Decide and audit", "2. Outcomes and learning", "3. History and model",
     "4. Evaluation"])

# ---------------------------------------------------------------- decide
with decide_tab:
    ids = engine.unseen["application_id"].tolist()
    if st.button("Find an application with conflicting sources"):
        start = ids.index(st.session_state.get("application", ids[0]))
        for candidate in ids[start + 1:] + ids[:start + 1]:
            if engine.decide(candidate, save=False)["conflicts"]:
                st.session_state["application"] = candidate
                break
    chosen = st.selectbox("Application", ids, key="application")

    st.subheader("Evidence")
    st.write("Edit a value to try a what-if. Clear a value to make that fact missing.")
    original = pd.DataFrame(engine.facts.get(chosen, []))
    edited = st.data_editor(original, key=f"facts_{chosen}", hide_index=True,
                            disabled=["field", "source", "date"], width="stretch")
    facts = edited.dropna(subset=["value"]).to_dict("records")
    changed = not edited.equals(original)

    result = engine.decide(chosen, facts=facts, save=False)

    a, b, c = st.columns(3)
    a.metric("Decision", result["decision"].replace("_", " "))
    b.metric("Risk of not repaying", f"{result['risk']:.0%}")
    c.metric("Confidence (our score)", f"{result['confidence']:.0%}")

    left, right = st.columns(2)
    with left:
        st.subheader("Why")
        for rule in result["rules_triggered"]:
            st.warning(rule)
        if not result["rules_triggered"]:
            st.success(f"No rule was triggered. Approve below {settings.APPROVE_BELOW:.0%} "
                       f"risk, reject above {settings.REJECT_ABOVE:.0%}.")
        for sentence in result["reasoning"]:
            st.write("-", sentence)
        for conflict in result["conflicts"]:
            st.error(f"{label(conflict['field']).title()}: {conflict['used_source']} says "
                     f"{conflict['used']:g}, {conflict['other_source']} says "
                     f"{conflict['other']:g}")
        if result["missing"]:
            st.info("Missing: " + ", ".join(map(label, result["missing"])))
    with right:
        st.subheader("What pushed the risk")
        st.write("Above zero raises risk, below zero lowers it.")
        st.bar_chart(pd.Series(result["contributions"], name="push"), horizontal=True)
        st.write("Confidence is these four numbers multiplied together:")
        st.dataframe(pd.DataFrame([result["confidence_parts"]]), hide_index=True)

    st.subheader("Evidence graph")
    st.graphviz_chart(to_dot(evidence_graph(result)), width="stretch")

    with st.expander("Machine-readable audit trail (JSON)"):
        st.json(result)
        st.download_button("Download JSON", json.dumps(result, indent=2),
                           f"audit_{chosen}.json", "application/json")

    if changed:
        st.info("You edited the evidence. What-if results are not saved to history.")
    elif st.button("Save this decision", type="primary"):
        saved = engine.decide(chosen)
        st.session_state["last_saved"] = saved["decision_id"]
        st.success(f"Saved as decision {saved['decision_id']}.")

    last = st.session_state.get("last_saved")
    if last and engine.db.rows("SELECT 1 FROM decisions WHERE decision_id=?", (last,)):
        if st.button(f"Reveal what happened for decision {last}"):
            outcome = record_outcome(engine, last)
            st.write("Result:", "did NOT repay" if outcome["defaulted"] else "repaid")
            if outcome["correct"] is None:
                st.write("It went to a human, so it is not scored right or wrong.")
            elif outcome["correct"]:
                st.success("The decision was correct.")
            else:
                st.error(f"The decision was wrong. Likely cause: {outcome['cause']}")

# ---------------------------------------------------------------- learn
with learn_tab:
    st.write("Decide many unseen applications, reveal their results and learn from them. "
             "Simulation assumption: we also learn what rejected applicants would have done.")
    count = st.slider("How many applications", 100, 1000, 300, 100)
    left, middle, right = st.columns(3)
    if left.button("Run simulation", type="primary"):
        with st.spinner("Deciding and checking results..."):
            done = simulate(engine, count)
        st.success(f"Processed {done} applications.")
    if middle.button("Recalibrate model"):
        version = recalibrate(engine)
        if version:
            st.success(f"Model updated to version {version}.")
        else:
            st.warning("Need at least 100 new results first.")
    if right.button("Reset history"):
        engine.db.reset()
        engine.db.close()
        st.cache_resource.clear()
        st.cache_data.clear()
        st.session_state.pop("last_saved", None)
        st.rerun()

    st.subheader("How much each source is trusted")
    pairs = sorted({(f["source"], f["field"])
                    for facts_list in list(engine.facts.values())[:200] for f in facts_list})
    st.dataframe(pd.DataFrame([{
        "source": s, "fact": label(f), "start": settings.START_TRUST[s],
        "now": round(trust(engine.db, s, f), 3)} for s, f in pairs]), hide_index=True)

    results = summary(engine)
    if len(results):
        st.subheader("Predicted against actual")
        table = results.groupby("decision").agg(
            applications=("defaulted", "size"),
            predicted_default_rate=("risk", "mean"),
            actual_default_rate=("defaulted", "mean"))
        st.dataframe(table.round(3))
        scored = results.dropna(subset=["correct"])
        if len(scored):
            st.metric("Automatic decisions that were correct", f"{scored['correct'].mean():.1%}")
        causes = results["cause"].dropna().str.split(":").str[0].value_counts()
        if len(causes):
            st.subheader("Causes of wrong decisions")
            st.bar_chart(causes, horizontal=True)

# ---------------------------------------------------------------- history
with history_tab:
    st.subheader("Last 100 saved decisions")
    st.dataframe(pd.DataFrame(engine.db.rows(
        "SELECT d.decision_id, d.application_id, d.decision, d.risk, d.confidence, "
        "d.model_version, o.defaulted, o.cause FROM decisions d "
        "LEFT JOIN outcomes o USING (decision_id) ORDER BY d.decision_id DESC LIMIT 100")),
        hide_index=True)
    st.subheader("Model quality on unseen applications")
    st.dataframe(pd.DataFrame(quality(engine.calibration()[0]).items(),
                              columns=["measure", "value"]), hide_index=True)
    st.write("AUC runs from 0.5 (guessing) to 1 (perfect). "
             "A lower Brier score means better probabilities.")

# ---------------------------------------------------------------- evaluation
with evaluation_tab:
    st.write("These checks take about half a minute and save nothing.")
    if st.button("Run evaluation"):
        with st.spinner("Evaluating..."):
            decisions = analysis.decide_all(engine)
            table, count = analysis.audit_value(engine, decisions)
        st.subheader(f"Does auditing help? {count} applicants who overstated income")
        st.dataframe(table.round(3))
        st.subheader("Age groups")
        st.dataframe(analysis.fairness_by_age(decisions).round(3), hide_index=True)
        st.write("A difference between groups is a reason to investigate. "
                 "Similar numbers would not prove the system is fair.")
        st.subheader("Choosing the risk limits")
        st.dataframe(analysis.limit_sweep(engine).round(3), hide_index=True)
        st.write("Measured on calibration applications, using model risk only.")
