"""Project 1: Breast Cancer Prediction (binary classification).

Compares several classifiers with cross-validation, tunes the best one,
evaluates on a held-out test set and saves plots + the trained model.
"""
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# SVC(probability=True) is deprecated in newer scikit-learn; it still works fine here.
warnings.filterwarnings("ignore", category=FutureWarning)

OUT = Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)
SEED = 42


def main():
    data = load_breast_cancer(as_frame=True)
    X, y = data.data, data.target  # target: 0 = malignant, 1 = benign
    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")
    print("Class balance:", y.value_counts().to_dict(), "(0=malignant, 1=benign)")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )

    models = {
        "Logistic Regression": Pipeline(
            [("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=2000))]
        ),
        "SVM (RBF)": Pipeline(
            [("scale", StandardScaler()), ("clf", SVC(probability=True, random_state=SEED))]
        ),
        "Random Forest": Pipeline(
            [("clf", RandomForestClassifier(n_estimators=300, random_state=SEED))]
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = {}
    for name, model in models.items():
        s = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
        scores[name] = s
        print(f"{name:20s} CV ROC-AUC = {s.mean():.4f} +/- {s.std():.4f}")

    # Model comparison plot
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot(list(scores.values()), tick_labels=list(scores.keys()))
    ax.set_ylabel("ROC-AUC (5-fold CV)")
    ax.set_title("Model comparison")
    plt.setp(ax.get_xticklabels(), rotation=15)
    fig.tight_layout()
    fig.savefig(OUT / "model_comparison.png", dpi=150)
    plt.close(fig)

    # Tune an SVM
    grid = GridSearchCV(
        models["SVM (RBF)"],
        {"clf__C": [0.1, 1, 10, 100], "clf__gamma": ["scale", 0.01, 0.001]},
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    best = grid.best_estimator_
    print("Best SVM params:", grid.best_params_, f"(CV AUC {grid.best_score_:.4f})")

    # Final evaluation on held-out test set
    pred = best.predict(X_test)
    proba = best.predict_proba(X_test)[:, 1]
    print("\nTest set results")
    print(classification_report(y_test, pred, target_names=data.target_names))
    print(f"Test ROC-AUC: {roc_auc_score(y_test, proba):.4f}")

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, pred, display_labels=data.target_names, ax=ax, colorbar=False
    )
    ax.set_title("Confusion matrix (test)")
    fig.tight_layout()
    fig.savefig(OUT / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_predictions(y_test, proba, ax=ax, name="Tuned SVM")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_title("ROC curve (test)")
    fig.tight_layout()
    fig.savefig(OUT / "roc_curve.png", dpi=150)
    plt.close(fig)

    # Feature importance from a random forest (explainability)
    rf = models["Random Forest"].fit(X_train, y_train)
    imp = pd.Series(rf.named_steps["clf"].feature_importances_, index=X.columns)
    top = imp.sort_values().tail(10)
    fig, ax = plt.subplots(figsize=(6, 4))
    top.plot.barh(ax=ax)
    ax.set_title("Top 10 features (Random Forest)")
    fig.tight_layout()
    fig.savefig(OUT / "feature_importance.png", dpi=150)
    plt.close(fig)

    joblib.dump(best, OUT / "breast_cancer_svm.joblib")
    print(f"\nSaved model and plots to {OUT}")


if __name__ == "__main__":
    main()
