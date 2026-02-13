import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_curve,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    roc_auc_score
)


def ensure_results_dir():
    os.makedirs("results", exist_ok=True)


def evaluate_model(y_true, y_proba, model_name="Model", threshold=0.5):
    ensure_results_dir()

    # ROC-AUC
    roc_auc = roc_auc_score(y_true, y_proba)
    print(f"\n{model_name} ROC-AUC: {roc_auc:.4f}")

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_proba)

    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {model_name}")
    plt.legend()
    plt.savefig(f"results/{model_name}_roc_curve.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Apply threshold
    y_pred = (y_proba >= threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)

    plt.figure()
    disp.plot()
    plt.title(f"{model_name} Confusion Matrix (threshold={threshold})")
    plt.savefig(
        f"results/{model_name}_confusion_matrix_t{threshold}.png",
        dpi=200,
        bbox_inches="tight"
    )
    plt.close()

    print(f"\nConfusion Matrix (threshold={threshold}):")
    print(cm)

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred))

def print_top_logreg_coefficients(pipe, feature_names, top_n=10):
    logreg = pipe.named_steps["logreg"]
    coefs = logreg.coef_[0]

    coef_df = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coefs,
        "abs_coefficient": abs(coefs)
    }).sort_values("abs_coefficient", ascending=False)

    print(f"\nTop {top_n} logistic regression coefficients (standardised features):")
    for _, row in coef_df.head(top_n).iterrows():
        print(f"{row['feature']:45s} {row['coefficient']: .4f}")

    # Optional: save to CSV for the repo
    coef_df.drop(columns=["abs_coefficient"]).to_csv("results/logreg_coefficients.csv", index=False)

    return coef_df