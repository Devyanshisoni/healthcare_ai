"""Flask web application: AI-Based Healthcare Disease Prediction System."""
import json
import os
import sqlite3
import warnings
from datetime import datetime

import joblib
import pandas as pd
from flask import Flask, abort, g, redirect, render_template, request, url_for

from config import DISEASES

warnings.filterwarnings("ignore")
BASE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE, "history.db")

app = Flask(__name__)

MODELS = {k: joblib.load(os.path.join(BASE, "models", f"{k}_model.joblib")) for k in DISEASES}
with open(os.path.join(BASE, "models", "summary.json")) as f:
    SUMMARY = json.load(f)

AWARENESS = {
    "diabetes": [
        "Maintain a healthy weight and stay physically active (about 150 minutes of exercise per week).",
        "Limit sugary drinks and refined carbohydrates; prefer whole grains, vegetables and pulses.",
        "Get fasting glucose / HbA1c checked regularly, especially with a family history.",
    ],
    "heart": [
        "Avoid smoking and limit salt, fried and processed foods.",
        "Monitor blood pressure and cholesterol regularly.",
        "Chest pain, breathlessness or pain spreading to the arm/jaw needs urgent medical attention.",
    ],
    "liver": [
        "Limit or avoid alcohol and avoid unnecessary self-medication.",
        "Get vaccinated for Hepatitis A and B where advised.",
        "Yellowing of eyes/skin, dark urine or persistent fatigue should be checked by a doctor.",
    ],
}


# ---------- optional prediction history (SQLite) ----------
def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
        g.db.execute("""CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, disease TEXT,
            probability REAL, risk TEXT)""")
    return g.db


@app.teardown_appcontext
def close_db(_):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def risk_category(p):
    if p < 0.35:
        return "Low", "low"
    if p < 0.65:
        return "Moderate", "moderate"
    return "High", "high"


def parse_form(cfg, form):
    """Validate every field against its allowed range; return (values, errors)."""
    values, errors = {}, []
    for name, label, lo, hi, _default, _step, _hint in cfg["features"]:
        raw = form.get(name, "").strip()
        if raw == "":
            errors.append(f"{label} is required.")
            continue
        try:
            val = float(raw)
        except ValueError:
            errors.append(f"{label} must be a number.")
            continue
        if name in cfg["categorical"]:
            if val not in [c[0] for c in cfg["categorical"][name]]:
                errors.append(f"{label}: invalid choice.")
                continue
        elif not (lo <= val <= hi):
            errors.append(f"{label} must be between {lo} and {hi}.")
            continue
        values[name] = val
    return values, errors


# ---------- routes ----------
@app.route("/")
def home():
    return render_template("home.html", diseases=DISEASES, summary=SUMMARY)


@app.route("/predict/<disease>", methods=["GET", "POST"])
def predict(disease):
    cfg = DISEASES.get(disease) or abort(404)
    if request.method == "GET":
        return render_template("form.html", key=disease, cfg=cfg, errors=[], values={},
                               info=SUMMARY[disease])

    values, errors = parse_form(cfg, request.form)
    if errors:
        return render_template("form.html", key=disease, cfg=cfg, errors=errors,
                               values=request.form, info=SUMMARY[disease]), 400

    X = pd.DataFrame([values])[[f[0] for f in cfg["features"]]]
    prob = float(MODELS[disease].predict_proba(X)[0][1])
    level, css = risk_category(prob)

    # Top contributing factors (global feature importance of the chosen model)
    imp = sorted(SUMMARY[disease]["feature_importance"].items(), key=lambda x: -x[1])[:5]
    labels = {f[0]: f[1] for f in cfg["features"]}
    top = [(labels[n], round(v * 100, 1)) for n, v in imp]

    db = get_db()
    db.execute("INSERT INTO history (ts, disease, probability, risk) VALUES (?,?,?,?)",
               (datetime.now().strftime("%Y-%m-%d %H:%M"), cfg["title"], prob, level))
    db.commit()

    return render_template("result.html", key=disease, cfg=cfg, prob=round(prob * 100, 1),
                           level=level, css=css, top=top, tips=AWARENESS[disease],
                           info=SUMMARY[disease], values=values, labels=labels)


@app.route("/models")
def models_page():
    return render_template("models.html", summary=SUMMARY)


@app.route("/history")
def history():
    rows = get_db().execute("SELECT * FROM history ORDER BY id DESC LIMIT 50").fetchall()
    return render_template("history.html", rows=rows)


@app.route("/history/clear", methods=["POST"])
def clear_history():
    get_db().execute("DELETE FROM history")
    get_db().commit()
    return redirect(url_for("history"))


@app.route("/about")
def about():
    return render_template("about.html")


if __name__ == "__main__":
    app.run(debug=True)
