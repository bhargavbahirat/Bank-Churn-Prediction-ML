"""
Bank Customer Churn Prediction
Step 3: Model Training – Logistic Regression, Random Forest, XGBoost
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os
import joblib
import time
import warnings

from sklearn.linear_model   import LogisticRegression
from sklearn.ensemble       import RandomForestClassifier
from xgboost                import XGBClassifier
from sklearn.metrics        import (accuracy_score, precision_score,
                                    recall_score, f1_score, roc_auc_score,
                                    classification_report)

warnings.filterwarnings("ignore")

MODEL_DIR  = "models"
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Load preprocessed data ────────────────────────────────────────────────────
print("=" * 60)
print("BANK CUSTOMER CHURN – MODEL TRAINING")
print("=" * 60)

X_train = pd.read_csv(os.path.join(MODEL_DIR, "X_train.csv"))
X_test  = pd.read_csv(os.path.join(MODEL_DIR, "X_test.csv"))
y_train = pd.read_csv(os.path.join(MODEL_DIR, "y_train.csv")).squeeze()
y_test  = pd.read_csv(os.path.join(MODEL_DIR, "y_test.csv")).squeeze()

print(f"\nTrain: {X_train.shape}  |  Test: {X_test.shape}")
print(f"Train churn after SMOTE: {y_train.mean()*100:.1f}%")

# ── Model definitions ─────────────────────────────────────────────────────────
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, random_state=42, C=1.0, solver="lbfgs"),

    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=10,
        min_samples_split=5, random_state=42, n_jobs=-1),

    "XGBoost": XGBClassifier(
        n_estimators=200, max_depth=6,
        learning_rate=0.1, subsample=0.8,
        colsample_bytree=0.8, use_label_encoder=False,
        eval_metric="logloss", random_state=42, n_jobs=-1),
}

# ── Train and evaluate ────────────────────────────────────────────────────────
results   = {}
trained   = {}

for name, model in models.items():
    print(f"\n{'─'*50}")
    print(f"Training: {name}")
    t0 = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - t0

    y_pred      = model.predict(X_test)
    y_pred_prob = model.predict_proba(X_test)[:, 1]

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred)
    roc  = roc_auc_score(y_test, y_pred_prob)

    results[name] = {
        "Accuracy" : round(acc  * 100, 2),
        "Precision": round(prec * 100, 2),
        "Recall"   : round(rec  * 100, 2),
        "F1-Score" : round(f1   * 100, 2),
        "ROC-AUC"  : round(roc  * 100, 2),
        "Train Time (s)": round(elapsed, 2),
    }
    trained[name] = model

    print(f"  Accuracy  : {acc*100:.2f}%")
    print(f"  Precision : {prec*100:.2f}%")
    print(f"  Recall    : {rec*100:.2f}%")
    print(f"  F1-Score  : {f1*100:.2f}%")
    print(f"  ROC-AUC   : {roc*100:.2f}%")
    print(f"  Train time: {elapsed:.2f}s")
    print(f"\n  Classification Report:\n")
    print(classification_report(y_test, y_pred, target_names=["Stay", "Churn"]))

# ── Results table ─────────────────────────────────────────────────────────────
results_df = pd.DataFrame(results).T
print("\n" + "=" * 60)
print("COMPARISON TABLE")
print("=" * 60)
print(results_df.to_string())
results_df.to_csv(os.path.join(OUTPUT_DIR, "model_comparison.csv"))

# ── Best model ────────────────────────────────────────────────────────────────
best_name = results_df["F1-Score"].idxmax()
print(f"\nBest model by F1-Score: {best_name}  "
      f"({results_df.loc[best_name, 'F1-Score']:.2f}%)")

# ── Save all models ───────────────────────────────────────────────────────────
for name, model in trained.items():
    fname = name.lower().replace(" ", "_") + ".pkl"
    joblib.dump(model, os.path.join(MODEL_DIR, fname))
    print(f"[Saved] {name} → {MODEL_DIR}/{fname}")

joblib.dump(best_name, os.path.join(MODEL_DIR, "best_model_name.pkl"))

# ── VISUALISATIONS ─────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 14))
fig.patch.set_facecolor("#F8F9FA")
gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35)

model_names  = list(results.keys())
metric_names = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
colors_bar   = ["#3498DB", "#E74C3C", "#2ECC71"]
bar_width    = 0.22
x_pos        = np.arange(len(metric_names))

# ── Panel 1: Grouped bar chart ─────────────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, :])
for i, (mname, color) in enumerate(zip(model_names, colors_bar)):
    vals = [results[mname][m] for m in metric_names]
    offset = (i - 1) * bar_width
    bars = ax1.bar(x_pos + offset, vals, width=bar_width,
                   label=mname, color=color, alpha=0.85,
                   edgecolor="white", linewidth=0.5)
    for bar in bars:
        ax1.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.3,
                 f"{bar.get_height():.1f}",
                 ha="center", fontsize=8, fontweight="bold")

ax1.set_xticks(x_pos)
ax1.set_xticklabels(metric_names, fontsize=11)
ax1.set_ylabel("Score (%)", fontsize=11)
ax1.set_title("Model Performance Comparison", fontsize=14, fontweight="bold")
ax1.legend(fontsize=10)
ax1.set_ylim(0, 115)
ax1.grid(axis="y", alpha=0.3)

# ── Panel 2: ROC curves ────────────────────────────────────────────────────────
from sklearn.metrics import roc_curve

ax2 = fig.add_subplot(gs[1, 0])
for mname, color in zip(model_names, colors_bar):
    model = trained[mname]
    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = results[mname]["ROC-AUC"]
    ax2.plot(fpr, tpr, color=color, lw=2,
             label=f"{mname} (AUC={auc:.1f}%)")
ax2.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
ax2.set_xlabel("False Positive Rate", fontsize=11)
ax2.set_ylabel("True Positive Rate", fontsize=11)
ax2.set_title("ROC Curves", fontsize=13, fontweight="bold")
ax2.legend(fontsize=9)
ax2.grid(alpha=0.3)

# ── Panel 3: Feature importance (best model) ──────────────────────────────────
ax3 = fig.add_subplot(gs[1, 1])
best_model    = trained[best_name]
feature_names = X_train.columns.tolist()

if hasattr(best_model, "feature_importances_"):
    importances = best_model.feature_importances_
elif hasattr(best_model, "coef_"):
    importances = np.abs(best_model.coef_[0])
else:
    importances = np.ones(len(feature_names))

feat_df = (pd.DataFrame({"Feature": feature_names, "Importance": importances})
             .sort_values("Importance", ascending=True)
             .tail(10))

colors_fi = plt.cm.RdYlGn(np.linspace(0.3, 0.85, len(feat_df)))
ax3.barh(feat_df["Feature"], feat_df["Importance"],
         color=colors_fi, edgecolor="white", linewidth=0.4)
ax3.set_xlabel("Importance", fontsize=11)
ax3.set_title(f"Top Feature Importances\n({best_name})", fontsize=13, fontweight="bold")
ax3.grid(axis="x", alpha=0.3)

fig.suptitle("Bank Customer Churn – Model Training Results",
             fontsize=16, fontweight="bold", y=0.99, color="#2C3E50")

out_path = os.path.join(OUTPUT_DIR, "model_comparison.png")
plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print(f"\n[Saved] Model comparison chart → {out_path}")
print("\nStep 3 complete. Run step4_evaluation.py next.")