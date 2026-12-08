"""
Neurosymbolic Student AI Advisor
--------------------------------
NEURAL part   : MLP classifier predicts probability that a student is at risk of failing.
BRIDGE        : Converts numbers (features + neural probability) into symbolic facts.
SYMBOLIC part : Knowledge base of IF-THEN rules + forward-chaining inference engine
                that derives advice and records WHY (explanation trace).
Run:  python main.py            (demo on sample students)
      python main.py --interactive
"""
import sys
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

FEATURES = ["attendance", "avg_marks", "study_hours", "assignments", "prev_failures", "sleep_hours"]

# ---------------------------------------------------------------- 1. DATA
def make_dataset(n=2000, seed=42):
    rng = np.random.default_rng(seed)
    attendance = rng.uniform(40, 100, n)
    avg_marks = np.clip(rng.normal(60, 18, n), 0, 100)
    study = np.clip(rng.normal(3, 1.5, n), 0, 10)
    assign = rng.uniform(20, 100, n)
    fails = rng.poisson(0.6, n)
    sleep = np.clip(rng.normal(6.5, 1.3, n), 3, 10)
    X = np.column_stack([attendance, avg_marks, study, assign, fails, sleep])
    score = (-0.04 * (attendance - 75) - 0.06 * (avg_marks - 55) - 0.35 * (study - 2.5)
             - 0.03 * (assign - 60) + 0.5 * fails - 0.15 * (sleep - 6) + rng.normal(0, 0.8, n))
    y = (score > 0.3).astype(int)          # 1 = at risk
    return X, y

# ---------------------------------------------------------------- 2. NEURAL PART
def train_neural():
    X, y = make_dataset()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=1, stratify=y)
    scaler = StandardScaler().fit(Xtr)
    model = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=800, random_state=1)
    model.fit(scaler.transform(Xtr), ytr)
    pred = model.predict(scaler.transform(Xte))
    print(f"[NEURAL] Test accuracy: {accuracy_score(yte, pred):.3f}")
    print(classification_report(yte, pred, target_names=["safe", "at-risk"]))
    return model, scaler

# ---------------------------------------------------------------- 3. BRIDGE (neural -> symbolic)
def to_facts(student, p_risk):
    a, m, s, asg, f, sl = (student[k] for k in FEATURES)
    facts = set()
    facts.add("attendance_low" if a < 75 else "attendance_ok")
    facts.add("marks_low" if m < 50 else ("marks_high" if m >= 75 else "marks_ok"))
    facts.add("study_low" if s < 2 else "study_ok")
    facts.add("assignments_low" if asg < 60 else "assignments_ok")
    if f >= 2: facts.add("repeated_failures")
    facts.add("sleep_low" if sl < 6 else "sleep_ok")
    facts.add("neural_risk_high" if p_risk >= 0.6 else ("neural_risk_medium" if p_risk >= 0.35 else "neural_risk_low"))
    return facts

# ---------------------------------------------------------------- 4. SYMBOLIC PART (Knowledge base)
# Each rule: (name, {premises}, conclusion)  -> premises are ANDed
RULES = [
    ("R1",  {"attendance_low", "marks_low"},                "academic_danger"),
    ("R2",  {"neural_risk_high"},                           "high_risk"),
    ("R3",  {"academic_danger"},                            "high_risk"),          # symbolic override
    ("R4",  {"repeated_failures", "attendance_low"},        "high_risk"),          # fixes neural miss
    ("R5",  {"neural_risk_medium", "assignments_low"},      "high_risk"),
    ("R6",  {"neural_risk_medium"},                         "medium_risk"),
    ("R7",  {"neural_risk_low"},                            "low_risk"),
    ("R8",  {"attendance_low"},                             "advice_attendance"),
    ("R9",  {"study_low", "marks_low"},                     "advice_study_plan"),
    ("R10", {"assignments_low"},                            "advice_assignments"),
    ("R11", {"sleep_low", "study_low"},                     "advice_sleep"),
    ("R12", {"high_risk"},                                  "advice_mentor"),
    ("R13", {"repeated_failures"},                           "advice_remedial"),
    ("R14", {"low_risk", "marks_high"},                      "advice_advanced"),
    ("R15", {"marks_low", "assignments_ok", "attendance_ok"},  "advice_exam_prep"),
    ("R16", {"sleep_low", "assignments_low"},                  "advice_wellbeing"),
    ("R17", {"neural_risk_high", "repeated_failures"},         "advice_counselling"),
]

ADVICE = {
    "advice_attendance":  "Raise attendance above 75% (exam eligibility risk).",
    "advice_study_plan":  "Follow a structured plan: at least 2-3 study hours/day with weekly revision.",
    "advice_assignments": "Submit pending assignments; they are an easy source of marks.",
    "advice_sleep":       "Improve sleep (7+ hours) - it is hurting your study efficiency.",
    "advice_mentor":      "Meet your faculty mentor this week for a recovery plan.",
    "advice_remedial":    "Join remedial / backlog classes for failed subjects.",
    "advice_advanced":    "You are doing great - try advanced projects or peer tutoring.",
    "advice_exam_prep":   "You attend and submit work but marks are low - focus on previous-year papers and doubt sessions.",
    "advice_wellbeing":   "Poor sleep plus missed assignments suggests overload - talk to a counsellor about workload.",
    "advice_counselling": "High risk with past failures - book a counselling session with your academic advisor.",
}

def forward_chain(facts, rules=RULES):
    """Apply rules repeatedly until no new fact is derived. Return all facts + explanation trace."""
    known, trace = set(facts), []
    changed = True
    while changed:
        changed = False
        for name, premises, concl in rules:
            if premises <= known and concl not in known:
                known.add(concl)
                trace.append((name, sorted(premises), concl))
                changed = True
    return known, trace

def risk_level(known):
    for lvl in ("high_risk", "medium_risk", "low_risk"):
        if lvl in known: return lvl
    return "unknown"

# ---------------------------------------------------------------- 5. HYBRID PIPELINE
def advise(model, scaler, student):
    x = scaler.transform([[student[k] for k in FEATURES]])
    p = model.predict_proba(x)[0][1]
    facts = to_facts(student, p)
    known, trace = forward_chain(facts)
    level = risk_level(known)
    print("=" * 66)
    print("Student:", student)
    print(f"[NEURAL]   P(at-risk) = {p:.2f}")
    print(f"[FACTS]    {sorted(facts)}")
    print(f"[SYMBOLIC] Final risk level: {level.upper()}")
    if "neural_risk_high" not in facts and level == "high_risk":
        print("           ** Symbolic rules OVERRODE the neural prediction **")
    print("[WHY]      Inference trace:")
    for name, prem, concl in trace:
        print(f"             {name}: {' AND '.join(prem)}  =>  {concl}")
    print("[ADVICE]")
    tips = [ADVICE[k] for k in ADVICE if k in known]
    for t in tips or ["Keep up the current routine."]:
        print("   -", t)

SAMPLES = [
    dict(attendance=92, avg_marks=82, study_hours=4,   assignments=95, prev_failures=0, sleep_hours=7.5),
    dict(attendance=62, avg_marks=41, study_hours=1,   assignments=40, prev_failures=2, sleep_hours=5),
    dict(attendance=70, avg_marks=68, study_hours=3,   assignments=50, prev_failures=0, sleep_hours=6.5),
    dict(attendance=65, avg_marks=70, study_hours=3.5, assignments=85, prev_failures=2, sleep_hours=7),
    dict(attendance=85, avg_marks=45, study_hours=2.5, assignments=80, prev_failures=0, sleep_hours=7),
]

def interactive(model, scaler):
    print("Enter student details (Ctrl+C to quit)")
    while True:
        try:
            s = {k: float(input(f"  {k}: ")) for k in FEATURES}
        except (ValueError, KeyboardInterrupt, EOFError):
            break
        advise(model, scaler, s)

if __name__ == "__main__":
    model, scaler = train_neural()
    if "--interactive" in sys.argv:
        interactive(model, scaler)
    else:
        for s in SAMPLES:
            advise(model, scaler, s)
