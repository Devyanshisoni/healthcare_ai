"""Generate SYNTHETIC demo datasets for heart and liver modules.

These are NOT real patient data. They only exist so the application runs end to end
when the real UCI files are not available. For the actual project, download:
  * UCI Heart Disease (Cleveland)  -> save as data/heart.csv  (column 'target' = 0/1)
  * UCI Indian Liver Patient (ILPD) -> save as data/liver.csv (column 'Dataset' = 1/2,
    Gender as Male/Female)
and delete data/*.SYNTHETIC marker files, then re-run train_models.py.
"""
import os
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
os.makedirs("data", exist_ok=True)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def make_heart(n=600):
    age = rng.normal(54, 9, n).clip(29, 77).round()
    sex = rng.binomial(1, 0.68, n)
    cp = rng.choice([0, 1, 2, 3], n, p=[0.07, 0.17, 0.28, 0.48])
    trestbps = rng.normal(131, 17, n).clip(94, 200).round()
    chol = rng.normal(246, 52, n).clip(126, 564).round()
    fbs = rng.binomial(1, 0.15, n)
    restecg = rng.choice([0, 1, 2], n, p=[0.5, 0.48, 0.02])
    thalach = (205 - 0.8 * age + rng.normal(0, 18, n)).clip(71, 202).round()
    exang = rng.binomial(1, 0.33, n)
    oldpeak = rng.gamma(1.2, 0.9, n).clip(0, 6.2).round(1)
    slope = rng.choice([0, 1, 2], n, p=[0.08, 0.46, 0.46])
    z = (-5.0 + 0.045 * (age - 50) + 0.7 * sex + 0.55 * (cp == 3) + 0.012 * (trestbps - 130)
         + 0.004 * (chol - 240) - 0.03 * (thalach - 150) + 1.0 * exang + 0.7 * oldpeak
         + 0.4 * (slope == 1) + 3.6)
    target = rng.binomial(1, sigmoid(z))
    return pd.DataFrame(dict(age=age, sex=sex, cp=cp, trestbps=trestbps, chol=chol, fbs=fbs,
                             restecg=restecg, thalach=thalach, exang=exang, oldpeak=oldpeak,
                             slope=slope, target=target))


def make_liver(n=580):
    age = rng.normal(44, 16, n).clip(4, 90).round()
    gender = rng.binomial(1, 0.76, n)
    disease = rng.binomial(1, 0.71, n)  # 1 = liver patient (ILPD convention uses 1/2)
    tb = np.where(disease == 1, rng.lognormal(0.5, 1.0, n), rng.lognormal(-0.3, 0.4, n)).clip(0.4, 75).round(1)
    db = (tb * rng.uniform(0.25, 0.55, n)).clip(0.1, 30).round(1)
    alp = np.where(disease == 1, rng.lognormal(5.5, 0.6, n), rng.lognormal(5.1, 0.3, n)).clip(63, 2110).round()
    alt = np.where(disease == 1, rng.lognormal(3.9, 0.9, n), rng.lognormal(3.2, 0.4, n)).clip(10, 2000).round()
    ast = np.where(disease == 1, rng.lognormal(4.2, 0.9, n), rng.lognormal(3.3, 0.4, n)).clip(10, 4929).round()
    tp = rng.normal(6.5, 1.0, n).clip(2.7, 9.6).round(1)
    alb = (tp * rng.uniform(0.45, 0.55, n) - 0.35 * disease).clip(0.9, 5.5).round(1)
    ag = (alb / (tp - alb).clip(0.5, None)).clip(0.3, 2.8).round(2)
    return pd.DataFrame(dict(Age=age, Gender=gender, Total_Bilirubin=tb, Direct_Bilirubin=db,
                             Alkaline_Phosphotase=alp, Alamine_Aminotransferase=alt,
                             Aspartate_Aminotransferase=ast, Total_Protiens=tp, Albumin=alb,
                             Albumin_and_Globulin_Ratio=ag, Dataset=np.where(disease == 1, 1, 2)))


if __name__ == "__main__":
    if not os.path.exists("data/heart.csv"):
        make_heart().to_csv("data/heart.csv", index=False)
        open("data/heart.SYNTHETIC", "w").write("heart.csv is synthetic demo data")
        print("Created synthetic data/heart.csv")
    if not os.path.exists("data/liver.csv"):
        make_liver().to_csv("data/liver.csv", index=False)
        open("data/liver.SYNTHETIC", "w").write("liver.csv is synthetic demo data")
        print("Created synthetic data/liver.csv")
