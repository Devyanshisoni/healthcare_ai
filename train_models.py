"""Train and evaluate LR / DT / RF / SVM for each disease; save best model with Joblib.

Best model is chosen by ROC-AUC on the test set, with recall as tie-breaker,
because for screening, missing a sick patient (false negative) is costly.
"""
import json
import os

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from config import DISEASES

os.makedirs("models", exist_ok=True)
os.makedirs("static/plots", exist_ok=True)
RANDOM_STATE = 42


def load_dataset(key, cfg):
    df = pd.read_csv(cfg["file"])
    df = df.drop_duplicates().reset_index(drop=True)

    if key == "liver":
        # ILPD: Dataset 1 = liver patient, 2 = non-patient -> convert to 1 / 0
        df["Dataset"] = (df["Dataset"] == 1).astype(int)
        if df["Gender"].dtype == object:  # encode categorical variable
            df["Gender"] = df["Gender"].str.strip().str.lower().map({"male": 1, "female": 0})
    if key == "heart":
        # Some UCI copies use 0-4 for severity: treat >0 as disease present
        df["target"] = (df["target"] > 0).astype(int)

    # Physiologically impossible zeros -> missing values (imputed in the pipeline)
    for col in cfg["zero_as_missing"]:
        df[col] = df[col].replace(0, np.nan)

    return df[[f[0] for f in cfg["features"]] + [cfg["target"]]]


def build_models():
    def pipe(clf):
        return Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("clf", clf),
        ])
    return {
        "Logistic Regression": pipe(LogisticRegression(max_iter=2000, class_weight="balanced")),
        "Decision Tree": pipe(DecisionTreeClassifier(max_depth=5, min_samples_leaf=10,
                                                     class_weight="balanced", random_state=RANDOM_STATE)),
        "Random Forest": pipe(RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                                     class_weight="balanced", random_state=RANDOM_STATE)),
        "SVM": pipe(SVC(kernel="rbf", probability=True, class_weight="balanced",
                        random_state=RANDOM_STATE)),
    }


def evaluate(model, X_test, y_test):
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    return {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, proba),
        "false_negative_rate": fn / (fn + tp) if (fn + tp) else 0.0,
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def main():
    summary = {}
    for key, cfg in DISEASES.items():
        print(f"\n=== {cfg['title']} ===")
        df = load_dataset(key, cfg)
        X, y = df.drop(columns=[cfg["target"]]), df[cfg["target"]]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

        results, fitted = {}, {}
        for name, model in build_models().items():
            model.fit(X_train, y_train)
            results[name] = evaluate(model, X_test, y_test)
            fitted[name] = model
            r = results[name]
            print(f"{name:22s} acc={r['accuracy']:.3f} prec={r['precision']:.3f} "
                  f"rec={r['recall']:.3f} f1={r['f1']:.3f} auc={r['roc_auc']:.3f}")

        best = max(results, key=lambda n: (round(results[n]["roc_auc"], 3), results[n]["recall"]))
        print("Best model:", best)
        joblib.dump(fitted[best], f"models/{key}_model.joblib")

        # Feature importance / coefficients for explanation on result page
        importances = None
        clf = fitted[best].named_steps["clf"]
        if hasattr(clf, "feature_importances_"):
            importances = clf.feature_importances_
        elif hasattr(clf, "coef_"):
            importances = np.abs(clf.coef_[0])
        if importances is not None:
            importances = importances / importances.sum()
            imp = dict(zip(X.columns, map(float, importances)))
        else:
            rf = fitted["Random Forest"].named_steps["clf"]
            imp = dict(zip(X.columns, map(float, rf.feature_importances_)))

        # Plots
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        names = list(results)
        metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
        width = 0.16
        for i, m in enumerate(metrics):
            axes[0].bar(np.arange(len(names)) + i * width, [results[n][m] for n in names], width, label=m)
        axes[0].set_xticks(np.arange(len(names)) + 2 * width)
        axes[0].set_xticklabels([n.replace(" ", "\n") for n in names], fontsize=8)
        axes[0].set_ylim(0, 1.05)
        axes[0].set_title("Model comparison")
        axes[0].legend(fontsize=7, ncol=3)
        sns.heatmap(results[best]["confusion_matrix"], annot=True, fmt="d", cmap="Blues", ax=axes[1],
                    xticklabels=["No disease", "Disease"], yticklabels=["No disease", "Disease"])
        axes[1].set_title(f"Confusion matrix – {best}")
        axes[1].set_xlabel("Predicted"); axes[1].set_ylabel("Actual")
        plt.tight_layout()
        plt.savefig(f"static/plots/{key}_eval.png", dpi=110)
        plt.close()

        summary[key] = {
            "title": cfg["title"], "source": cfg["source"], "best_model": best,
            "n_samples": int(len(df)), "n_train": int(len(X_train)), "n_test": int(len(X_test)),
            "positive_rate": float(y.mean()),
            "synthetic": os.path.exists(f"data/{key}.SYNTHETIC"),
            "results": results, "feature_importance": imp,
        }

    with open("models/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved models/*.joblib and models/summary.json")


if __name__ == "__main__":
    main()
