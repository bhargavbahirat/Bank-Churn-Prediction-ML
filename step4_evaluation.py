"""
Bank Customer Churn Prediction
Step 4: Model Evaluation – Confusion Matrices, Learning Curves, Final Selection
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os
import joblib
import warnings

from sklearn.metrics         import (confusion_matrix, classification_report,
                                     roc_curve, roc_auc_score,
                                     precision_recall_curve,
                                     average_precision_score,
                                     make_scorer, f1_score,
                                     accuracy_score, precision_score,
                                     recall_score)
from sklearn.model_selection import learning_curve
from sklearn.base            import clone

warnings.filterwarnings("ignore")

MODEL_DIR  = "models"
OUTPUT_DIR = "outputs"

# ── Load ──────────────────────────────────────────────────────────────────────
print("=" * 60)
print("BANK CUSTOMER CHURN – MODEL EVALUATION")
print("=" * 60)

X_train = pd.read_csv(os.path.join(MODEL_DIR, "X_train.csv"))
X_test  = pd.read_csv(os.path.join(MODEL_DIR, "X_test.csv"))

# Load labels and FORCE integer dtype regardless of what CSV stored
y_train = pd.read_csv(os.path.join(MODEL_DIR, "y_train.csv")).squeeze().astype(np.int32)
y_test  = pd.read_csv(os.path.join(MODEL_DIR, "y_test.csv")).squeeze().astype(np.int32)

# Safety assertion — catch label issues early
assert set(y_train.unique()) == {0, 1}, f"y_train labels unexpected: {y_train.unique()}"
assert set(y_test.unique())  == {0, 1}, f"y_test labels unexpected: {y_test.unique()}"

print(f"\ny_train dtype: {y_train.dtype}  unique: {sorted(y_train.unique())}")
print(f"y_test  dtype: {y_test.dtype}  unique: {sorted(y_test.unique())}")

model_files = {
    "Logistic Regression": "logistic_regression.pkl",
    "Random Forest"       : "random_forest.pkl",
    "XGBoost"             : "xgboost.pkl",
}
trained   = {name: joblib.load(os.path.join(MODEL_DIR, f)) for name, f in model_files.items()}
best_name = joblib.load(os.path.join(MODEL_DIR, "best_model_name.pkl"))

print(f"\nBest model (from Step 3): {best_name}")

model_names = list(trained.keys())
colors      = ["#3498DB", "#E74C3C", "#2ECC71"]

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 1 – Confusion matrices (all 3 models)
# ══════════════════════════════════════════════════════════════════════════════
fig1, axes = plt.subplots(1, 3, figsize=(16, 5))
fig1.patch.set_facecolor("#F8F9FA")

for ax, (name, model), color in zip(axes, trained.items(), colors):
    y_pred = model.predict(X_test)
    cm     = confusion_matrix(y_test, y_pred)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.set_title(name, fontsize=12, fontweight="bold")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Stay", "Churn"], fontsize=10)
    ax.set_yticklabels(["Stay", "Churn"], fontsize=10)
    ax.set_xlabel("Predicted", fontsize=10)
    ax.set_ylabel("Actual",    fontsize=10)
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    fontsize=13, fontweight="bold",
                    color="white" if cm[i, j] > thresh else "black")

fig1.colorbar(im, ax=axes[-1], shrink=0.8)
fig1.suptitle("Confusion Matrices – All Models", fontsize=15, fontweight="bold")
plt.tight_layout()
out1 = os.path.join(OUTPUT_DIR, "confusion_matrices.png")
plt.savefig(out1, dpi=150, bbox_inches="tight", facecolor=fig1.get_facecolor())
plt.close()
print(f"\n[Saved] Confusion matrices → {out1}")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 2 – Precision–Recall curves + Learning curve (best model)
# ══════════════════════════════════════════════════════════════════════════════
fig2 = plt.figure(figsize=(16, 6))
fig2.patch.set_facecolor("#F8F9FA")
gs = gridspec.GridSpec(1, 2, figure=fig2, wspace=0.35)

# ── Panel 1: Precision-Recall ──────────────────────────────────────────────────
ax_pr = fig2.add_subplot(gs[0, 0])
for (name, model), color in zip(trained.items(), colors):
    y_prob = model.predict_proba(X_test)[:, 1]
    prec, rec, _ = precision_recall_curve(y_test, y_prob)
    ap = average_precision_score(y_test, y_prob)
    ax_pr.plot(rec, prec, color=color, lw=2, label=f"{name} (AP={ap:.3f})")
ax_pr.set_xlabel("Recall",    fontsize=11)
ax_pr.set_ylabel("Precision", fontsize=11)
ax_pr.set_title("Precision–Recall Curves", fontsize=13, fontweight="bold")
ax_pr.legend(fontsize=9)
ax_pr.grid(alpha=0.3)

# ── Panel 2: Learning curve (best model) ──────────────────────────────────────
ax_lc = fig2.add_subplot(gs[0, 1])

# Use a fresh clone so learning_curve trains from scratch on clean int labels
fresh_model = clone(trained[best_name])

# Explicit scorer with pos_label declared — eliminates ambiguity entirely
f1_int_scorer = make_scorer(f1_score, pos_label=1)

train_sizes, train_scores, val_scores = learning_curve(
    fresh_model, X_train, y_train,
    cv=5,
    scoring=f1_int_scorer,
    train_sizes=np.linspace(0.1, 1.0, 10),
    n_jobs=1)                        # n_jobs=1 avoids joblib multiprocess issues on Windows

train_mean = train_scores.mean(axis=1) * 100
train_std  = train_scores.std(axis=1)  * 100
val_mean   = val_scores.mean(axis=1)   * 100
val_std    = val_scores.std(axis=1)    * 100

ax_lc.plot(train_sizes, train_mean, "o-", color="#3498DB", lw=2, label="Training F1")
ax_lc.fill_between(train_sizes, train_mean - train_std,
                   train_mean + train_std, alpha=0.15, color="#3498DB")
ax_lc.plot(train_sizes, val_mean, "s-", color="#E74C3C", lw=2, label="CV F1")
ax_lc.fill_between(train_sizes, val_mean - val_std,
                   val_mean + val_std, alpha=0.15, color="#E74C3C")
ax_lc.set_xlabel("Training Set Size", fontsize=11)
ax_lc.set_ylabel("F1-Score (%)",      fontsize=11)
ax_lc.set_title(f"Learning Curve – {best_name}", fontsize=13, fontweight="bold")
ax_lc.legend(fontsize=10)
ax_lc.grid(alpha=0.3)

fig2.suptitle("Precision–Recall & Learning Curve Analysis",
              fontsize=14, fontweight="bold")
out2 = os.path.join(OUTPUT_DIR, "pr_learning_curves.png")
plt.savefig(out2, dpi=150, bbox_inches="tight", facecolor=fig2.get_facecolor())
plt.close()
print(f"[Saved] PR & learning curves → {out2}")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 3 – Detailed evaluation of best model
# ══════════════════════════════════════════════════════════════════════════════
fig3, axes3 = plt.subplots(1, 2, figsize=(14, 5))
fig3.patch.set_facecolor("#F8F9FA")

best_model  = trained[best_name]
y_pred_best = best_model.predict(X_test)
y_prob_best = best_model.predict_proba(X_test)[:, 1]

# ── Probability distribution ──────────────────────────────────────────────────
ax_pd = axes3[0]
ax_pd.hist(y_prob_best[y_test == 0], bins=40, alpha=0.65, color="#2ECC71",
           label="Actual: Stay",  edgecolor="white", linewidth=0.3)
ax_pd.hist(y_prob_best[y_test == 1], bins=40, alpha=0.65, color="#E74C3C",
           label="Actual: Churn", edgecolor="white", linewidth=0.3)
ax_pd.axvline(0.5, color="black", linestyle="--", lw=1.5, label="Threshold=0.5")
ax_pd.set_xlabel("Predicted Probability of Churn", fontsize=11)
ax_pd.set_ylabel("Count", fontsize=11)
ax_pd.set_title(f"Prediction Probability Distribution\n({best_name})",
                fontsize=12, fontweight="bold")
ax_pd.legend(fontsize=9)
ax_pd.grid(alpha=0.3)

# ── ROC for best model ────────────────────────────────────────────────────────
ax_roc = axes3[1]
fpr, tpr, _ = roc_curve(y_test, y_prob_best)
auc_val     = roc_auc_score(y_test, y_prob_best)
ax_roc.plot(fpr, tpr, color="#3498DB", lw=2.5,
            label=f"ROC Curve (AUC = {auc_val:.4f})")
ax_roc.fill_between(fpr, tpr, alpha=0.10, color="#3498DB")
ax_roc.plot([0,1],[0,1], "k--", lw=1, alpha=0.5, label="Random Classifier")
ax_roc.set_xlabel("False Positive Rate", fontsize=11)
ax_roc.set_ylabel("True Positive Rate",  fontsize=11)
ax_roc.set_title(f"ROC Curve – {best_name}", fontsize=12, fontweight="bold")
ax_roc.legend(fontsize=10)
ax_roc.grid(alpha=0.3)

fig3.suptitle(f"Detailed Evaluation – Best Model: {best_name}",
              fontsize=14, fontweight="bold")
plt.tight_layout()
out3 = os.path.join(OUTPUT_DIR, "best_model_evaluation.png")
plt.savefig(out3, dpi=150, bbox_inches="tight", facecolor=fig3.get_facecolor())
plt.close()
print(f"[Saved] Best model evaluation → {out3}")

# ── Final summary ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print(f"FINAL SELECTION: {best_name}")
print("=" * 60)
print("\nClassification Report on test set:\n")
print(classification_report(y_test, y_pred_best, target_names=["Stay", "Churn"]))
print(f"  Accuracy  : {accuracy_score(y_test, y_pred_best)*100:.2f}%")
print(f"  Precision : {precision_score(y_test, y_pred_best)*100:.2f}%")
print(f"  Recall    : {recall_score(y_test, y_pred_best)*100:.2f}%")
print(f"  F1-Score  : {f1_score(y_test, y_pred_best)*100:.2f}%")
print(f"  ROC-AUC   : {auc_val*100:.2f}%")

# Save best model for the app
joblib.dump(best_model, os.path.join(MODEL_DIR, "best_model.pkl"))
print(f"\n[Saved] Best model → {os.path.join(MODEL_DIR, 'best_model.pkl')}")
print("\nStep 4 complete. Run step5_app.py (Streamlit app) next.")