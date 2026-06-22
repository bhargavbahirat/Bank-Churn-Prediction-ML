"""
Bank Customer Churn Prediction
Step 2: Preprocessing – Encoding, Scaling, SMOTE
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import joblib
import warnings

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")

DATA_PATH  = "data/Churn_Modelling.csv"
OUTPUT_DIR = "outputs"
MODEL_DIR  = "models"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR,  exist_ok=True)

# ── Load ──────────────────────────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH)
print("=" * 60)
print("BANK CUSTOMER CHURN – PREPROCESSING")
print("=" * 60)
print(f"\nRaw shape: {df.shape}")

# ── 1. Drop irrelevant columns ─────────────────────────────────────────────────
drop_cols = ["RowNumber", "CustomerId", "Surname"]
df = df.drop(columns=drop_cols)
print(f"\nDropped columns : {drop_cols}")
print(f"Shape after drop: {df.shape}")

# ── 2. Encode categorical features ────────────────────────────────────────────
# Gender: binary label encode (Male=1, Female=0)
le_gender = LabelEncoder()
df["Gender"] = le_gender.fit_transform(df["Gender"])
print(f"\nGender encoding : {dict(zip(le_gender.classes_, le_gender.transform(le_gender.classes_)))}")

# Geography: one-hot encode
df = pd.get_dummies(df, columns=["Geography"], drop_first=False)
bool_cols = df.select_dtypes(include="bool").columns.tolist()
df[bool_cols] = df[bool_cols].astype(int)
geo_cols = [c for c in df.columns if c.startswith("Geography_")]
print(f"Geography OHE columns created: {geo_cols}")

print(f"\nFeatures after encoding:")
print(df.columns.tolist())

# ── 3. Split features / target ────────────────────────────────────────────────
X = df.drop("Exited", axis=1)
y = df["Exited"].astype(int)   # ← ensure integer from the start

FEATURE_NAMES = X.columns.tolist()
print(f"\nFeatures ({len(FEATURE_NAMES)}): {FEATURE_NAMES}")
print(f"Target dtype : {y.dtype}  (must be int)")

# ── 4. Train / test split ─────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\nTrain size : {X_train.shape[0]:,} rows")
print(f"Test  size : {X_test.shape[0]:,} rows")
print(f"Train churn: {y_train.mean()*100:.1f}%")
print(f"Test  churn: {y_test.mean()*100:.1f}%")

# ── 5. Feature scaling ────────────────────────────────────────────────────────
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

X_train_scaled = pd.DataFrame(X_train_scaled, columns=FEATURE_NAMES)
X_test_scaled  = pd.DataFrame(X_test_scaled,  columns=FEATURE_NAMES)

print("\nStandardScaler applied.")

# ── 6. SMOTE to handle class imbalance ────────────────────────────────────────
print("\n--- Class imbalance before SMOTE ---")
print(y_train.value_counts())

smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)

# ── KEY FIX: SMOTE returns a numpy array that may be float64.
#    Cast explicitly to int32 so all downstream CV scorers see integer labels.
y_train_resampled = y_train_resampled.astype(np.int32)
y_test_int        = y_test.astype(np.int32)

print("\n--- Class distribution after SMOTE ---")
unique, counts = np.unique(y_train_resampled, return_counts=True)
for u, c in zip(unique, counts):
    label = "Stay" if u == 0 else "Churn"
    print(f"  {u} ({label:5s}): {c:,}")

print(f"\ny_train dtype after fix : {y_train_resampled.dtype}  ← must be int32")
print(f"y_test  dtype after fix : {y_test_int.dtype}  ← must be int32")
print(f"Resampled train size: {len(X_train_resampled):,} rows")

# ── 7. Visualisation: before vs after SMOTE ───────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
fig.patch.set_facecolor("#F8F9FA")

before_counts = y_train.value_counts()
after_counts  = pd.Series(y_train_resampled).value_counts()

for ax, counts_data, title in zip(
        axes,
        [before_counts, after_counts],
        ["Before SMOTE", "After SMOTE"]):
    bars = ax.bar(["Not Churned (0)", "Churned (1)"],
                  [counts_data.get(0, 0), counts_data.get(1, 0)],
                  color=["#2ECC71", "#E74C3C"], edgecolor="white", linewidth=0.5)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 30,
                f"{int(bar.get_height()):,}",
                ha="center", fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_ylabel("Count", fontsize=11)
    ax.set_ylim(0, max(counts_data.values) * 1.2)
    ax.grid(axis="y", alpha=0.3)

plt.suptitle("Class Balance: Before vs After SMOTE", fontsize=14, fontweight="bold")
plt.tight_layout()
out_smote = os.path.join(OUTPUT_DIR, "smote_balance.png")
plt.savefig(out_smote, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print(f"\n[Saved] SMOTE balance chart → {out_smote}")

# ── 8. Save preprocessed data and artifacts ───────────────────────────────────
X_train_resampled.to_csv(os.path.join(MODEL_DIR, "X_train.csv"), index=False)
X_test_scaled.to_csv(    os.path.join(MODEL_DIR, "X_test.csv"),  index=False)

# Save labels as integer Series — dtype preserved in CSV header
pd.Series(y_train_resampled, name="Exited", dtype=np.int32).to_csv(
    os.path.join(MODEL_DIR, "y_train.csv"), index=False)
pd.Series(y_test_int.values, name="Exited", dtype=np.int32).to_csv(
    os.path.join(MODEL_DIR, "y_test.csv"), index=False)

joblib.dump(scaler,        os.path.join(MODEL_DIR, "scaler.pkl"))
joblib.dump(le_gender,     os.path.join(MODEL_DIR, "label_encoder_gender.pkl"))
joblib.dump(FEATURE_NAMES, os.path.join(MODEL_DIR, "feature_names.pkl"))

# Quick verification
verify = pd.read_csv(os.path.join(MODEL_DIR, "y_train.csv")).squeeze()
print(f"\n[Verify] y_train.csv unique values on reload: {sorted(verify.unique())}  "
      f"dtype={verify.dtype}")
assert set(verify.unique()) == {0, 1}, "ERROR: y_train does not contain both 0 and 1!"
print("[Verify] PASSED — labels are clean integers 0 and 1.")

print(f"\n[Saved] Preprocessed data and artifacts → {MODEL_DIR}/")
print("\nStep 2 complete. Run step3_modeling.py next.")