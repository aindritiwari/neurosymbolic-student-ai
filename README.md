# Neurosymbolic Student AI Advisor

A hybrid AI system that predicts whether a student is at risk of failing and explains its decision.

- **Neural part:** MLP classifier (scikit-learn) outputs P(at-risk) from 6 features
  (attendance, marks, study hours, assignments, previous failures, sleep).
- **Bridge:** converts numbers and the neural output into symbolic facts (e.g. `attendance_low`).
- **Symbolic part:** knowledge base of 17 IF-THEN rules + forward-chaining inference engine.
- **Explainability:** every decision comes with the inference trace and personalised advice.
- **Override:** symbolic rules can correct the neural prediction (e.g. rule R4).

Test accuracy of the neural model: **84.5%** (synthetic data, 2,000 students).

## Run

```
python -m pip install -r requirements.txt
python main.py                # demo on sample students
python main.py --interactive  # enter your own student
python -m pip install streamlit
python -m streamlit run app.py   # web interface
```

## Files

| File | Purpose |
|---|---|
| `main.py` | Data, neural model, bridge, rule base, inference engine, CLI demo |
| `app.py` | Streamlit web interface (uses `main.py`) |
| `requirements.txt` | Python dependencies |
| `screenshots/` | Output screenshots and architecture diagram |

## Course

Symbolic AI and Knowledge Representation, Galgotias University.
Team: [Names / Roll numbers]
