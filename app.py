"""Streamlit frontend for the Neurosymbolic Student AI Advisor.
Run:  python -m streamlit run app.py
(Keep this file in the same folder as main.py)"""
import io
import contextlib
import streamlit as st
from main import (train_neural, to_facts, forward_chain, risk_level,
                  RULES, ADVICE, FEATURES)

st.set_page_config(page_title="Neurosymbolic Student Advisor", page_icon="🎓", layout="wide")


@st.cache_resource
def load_model():
    with contextlib.redirect_stdout(io.StringIO()):   # hide training printout
        return train_neural()


model, scaler = load_model()

st.title("🎓 Neurosymbolic Student AI Advisor")
st.caption("Neural network predicts risk  →  symbolic rules reason, override and explain")

# ---------------- Inputs ----------------
with st.sidebar:
    st.header("Student details")
    student = {
        "attendance":    st.slider("Attendance (%)", 0, 100, 65),
        "avg_marks":     st.slider("Average marks (%)", 0, 100, 70),
        "study_hours":   st.slider("Study hours per day", 0.0, 10.0, 3.5, 0.5),
        "assignments":   st.slider("Assignments submitted (%)", 0, 100, 85),
        "prev_failures": st.slider("Previous failures (backlogs)", 0, 6, 2),
        "sleep_hours":   st.slider("Sleep hours per night", 3.0, 10.0, 7.0, 0.5),
    }
    go = st.button("Get advice", type="primary", use_container_width=True)

if not go:
    st.info("Set the student's details in the sidebar and click **Get advice**.")
    st.stop()

# ---------------- Pipeline ----------------
x = scaler.transform([[student[k] for k in FEATURES]])
p = float(model.predict_proba(x)[0][1])
facts = to_facts(student, p)
known, trace = forward_chain(facts)
level = risk_level(known)
overridden = "neural_risk_high" not in facts and level == "high_risk"

# ---------------- Output ----------------
c1, c2, c3 = st.columns(3)
c1.metric("🧠 Neural: P(at-risk)", f"{p:.0%}")
c2.metric("📏 Rules fired", len(trace))
colour = {"high_risk": "🔴", "medium_risk": "🟠", "low_risk": "🟢"}.get(level, "⚪")
c3.metric("Final risk level", f"{colour} {level.replace('_', ' ').upper()}")

if overridden:
    st.warning("⚠️ **Symbolic rules OVERRODE the neural network.** "
               "The network predicted a low risk, but the knowledge base found a high-risk pattern.")

left, right = st.columns(2)
with left:
    st.subheader("1. Symbolic facts (from bridge)")
    st.write(", ".join(f"`{f}`" for f in sorted(facts)))
    st.subheader("2. Inference trace (why)")
    for name, prem, concl in trace:
        st.markdown(f"**{name}**: {' AND '.join(prem)} ⟹ `{concl}`")
with right:
    st.subheader("3. Personalised advice")
    tips = [ADVICE[k] for k in ADVICE if k in known]
    for t in tips or ["Keep up the current routine."]:
        st.success(t)

with st.expander("📚 View the full knowledge base (all rules)"):
    for name, prem, concl in RULES:
        st.markdown(f"**{name}**: IF {' AND '.join(sorted(prem))} THEN `{concl}`")
