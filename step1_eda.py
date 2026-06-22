"""
Bank Customer Churn Prediction
Step 1: Exploratory Data Analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
import os

warnings.filterwarnings("ignore")

DATA_PATH  = "data/Churn_Modelling.csv"
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Load ──────────────────────────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH)
print("=" * 60)
print("BANK CUSTOMER CHURN – EXPLORATORY DATA ANALYSIS")
print("=" * 60)

print(f"\nDataset shape : {df.shape[0]:,} rows × {df.shape[1]} columns")
print("\nFirst 5 rows:")
print(df.head())

print("\nColumn types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())

print("\nBasic statistics:")
print(df.describe())

# ── Churn summary ─────────────────────────────────────────────────────────────
churn_counts = df["Exited"].value_counts()
churn_pct    = df["Exited"].value_counts(normalize=True) * 100
print("\nChurn Distribution:")
print(f"  Not churned (0): {churn_counts[0]:,}  ({churn_pct[0]:.1f}%)")
print(f"  Churned     (1): {churn_counts[1]:,}  ({churn_pct[1]:.1f}%)")

# ── Numeric correlations ───────────────────────────────────────────────────────
numeric_cols = ["CreditScore", "Age", "Tenure", "Balance",
                "NumOfProducts", "HasCrCard", "IsActiveMember",
                "EstimatedSalary", "Exited"]
print("\nCorrelation with Exited (target):")
corr = df[numeric_cols].corr()["Exited"].drop("Exited").sort_values(key=abs, ascending=False)
print(corr.round(4))

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 1 – Overview dashboard
# ══════════════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(20, 22))
fig.patch.set_facecolor("#F8F9FA")
gs = gridspec.GridSpec(4, 3, figure=fig, hspace=0.45, wspace=0.35)

# Color palette
colors_main = ["#2ECC71", "#E74C3C"]   # green=stay, red=churn
palette     = {"0": "#2ECC71", "1": "#E74C3C"}

# ── 1. Churn pie ───────────────────────────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
wedges, texts, autotexts = ax1.pie(
    churn_counts, labels=["Not Churned", "Churned"],
    colors=colors_main, autopct="%1.1f%%",
    startangle=90, wedgeprops=dict(width=0.6),
    textprops={"fontsize": 11})
for at in autotexts:
    at.set_fontweight("bold")
ax1.set_title("Churn Distribution", fontsize=13, fontweight="bold", pad=12)

# ── 2. Age distribution ────────────────────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
for val, color, label in zip([0, 1], colors_main, ["Not Churned", "Churned"]):
    ax2.hist(df[df["Exited"] == val]["Age"], bins=30, alpha=0.65,
             color=color, label=label, edgecolor="white", linewidth=0.4)
ax2.set_xlabel("Age", fontsize=11)
ax2.set_ylabel("Count", fontsize=11)
ax2.set_title("Age Distribution by Churn", fontsize=13, fontweight="bold")
ax2.legend(fontsize=9)
ax2.grid(axis="y", alpha=0.3)

# ── 3. Credit score distribution ──────────────────────────────────────────────
ax3 = fig.add_subplot(gs[0, 2])
for val, color, label in zip([0, 1], colors_main, ["Not Churned", "Churned"]):
    ax3.hist(df[df["Exited"] == val]["CreditScore"], bins=30, alpha=0.65,
             color=color, label=label, edgecolor="white", linewidth=0.4)
ax3.set_xlabel("Credit Score", fontsize=11)
ax3.set_ylabel("Count", fontsize=11)
ax3.set_title("Credit Score Distribution", fontsize=13, fontweight="bold")
ax3.legend(fontsize=9)
ax3.grid(axis="y", alpha=0.3)

# ── 4. Geography churn rate ────────────────────────────────────────────────────
ax4 = fig.add_subplot(gs[1, 0])
geo_churn = (df.groupby("Geography")["Exited"]
               .mean()
               .mul(100)
               .reset_index()
               .rename(columns={"Exited": "ChurnRate"}))
bars = ax4.bar(geo_churn["Geography"], geo_churn["ChurnRate"],
               color=["#3498DB", "#E74C3C", "#F39C12"], edgecolor="white", linewidth=0.5)
for bar in bars:
    ax4.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
             f"{bar.get_height():.1f}%", ha="center", fontsize=10, fontweight="bold")
ax4.set_xlabel("Geography", fontsize=11)
ax4.set_ylabel("Churn Rate (%)", fontsize=11)
ax4.set_title("Churn Rate by Geography", fontsize=13, fontweight="bold")
ax4.set_ylim(0, geo_churn["ChurnRate"].max() * 1.25)
ax4.grid(axis="y", alpha=0.3)

# ── 5. Gender churn rate ───────────────────────────────────────────────────────
ax5 = fig.add_subplot(gs[1, 1])
gender_churn = (df.groupby("Gender")["Exited"]
                  .mean().mul(100)
                  .reset_index()
                  .rename(columns={"Exited": "ChurnRate"}))
bars = ax5.bar(gender_churn["Gender"], gender_churn["ChurnRate"],
               color=["#9B59B6", "#1ABC9C"], edgecolor="white", linewidth=0.5)
for bar in bars:
    ax5.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
             f"{bar.get_height():.1f}%", ha="center", fontsize=10, fontweight="bold")
ax5.set_xlabel("Gender", fontsize=11)
ax5.set_ylabel("Churn Rate (%)", fontsize=11)
ax5.set_title("Churn Rate by Gender", fontsize=13, fontweight="bold")
ax5.set_ylim(0, gender_churn["ChurnRate"].max() * 1.25)
ax5.grid(axis="y", alpha=0.3)

# ── 6. NumOfProducts churn rate ────────────────────────────────────────────────
ax6 = fig.add_subplot(gs[1, 2])
prod_churn = (df.groupby("NumOfProducts")["Exited"]
                .mean().mul(100)
                .reset_index()
                .rename(columns={"Exited": "ChurnRate"}))
colors_prod = ["#2ECC71" if x < 50 else "#E74C3C" for x in prod_churn["ChurnRate"]]
bars = ax6.bar(prod_churn["NumOfProducts"].astype(str), prod_churn["ChurnRate"],
               color=colors_prod, edgecolor="white", linewidth=0.5)
for bar in bars:
    ax6.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
             f"{bar.get_height():.1f}%", ha="center", fontsize=10, fontweight="bold")
ax6.set_xlabel("Number of Products", fontsize=11)
ax6.set_ylabel("Churn Rate (%)", fontsize=11)
ax6.set_title("Churn Rate by Number of Products", fontsize=13, fontweight="bold")
ax6.set_ylim(0, 110)
ax6.grid(axis="y", alpha=0.3)

# ── 7. Balance boxplot ─────────────────────────────────────────────────────────
ax7 = fig.add_subplot(gs[2, 0])
data_box = [df[df["Exited"] == 0]["Balance"], df[df["Exited"] == 1]["Balance"]]
bp = ax7.boxplot(data_box, patch_artist=True, notch=False,
                 medianprops=dict(color="black", linewidth=2))
for patch, color in zip(bp["boxes"], colors_main):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
ax7.set_xticklabels(["Not Churned", "Churned"])
ax7.set_ylabel("Balance", fontsize=11)
ax7.set_title("Balance Distribution by Churn", fontsize=13, fontweight="bold")
ax7.grid(axis="y", alpha=0.3)

# ── 8. Active member churn rate ────────────────────────────────────────────────
ax8 = fig.add_subplot(gs[2, 1])
active_churn = (df.groupby("IsActiveMember")["Exited"]
                  .mean().mul(100)
                  .reset_index()
                  .rename(columns={"Exited": "ChurnRate",
                                   "IsActiveMember": "Status"}))
active_churn["Status"] = active_churn["Status"].map({0: "Inactive", 1: "Active"})
bars = ax8.bar(active_churn["Status"], active_churn["ChurnRate"],
               color=["#E74C3C", "#2ECC71"], edgecolor="white", linewidth=0.5)
for bar in bars:
    ax8.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
             f"{bar.get_height():.1f}%", ha="center", fontsize=10, fontweight="bold")
ax8.set_ylabel("Churn Rate (%)", fontsize=11)
ax8.set_title("Churn Rate by Active Status", fontsize=13, fontweight="bold")
ax8.set_ylim(0, active_churn["ChurnRate"].max() * 1.25)
ax8.grid(axis="y", alpha=0.3)

# ── 9. Age boxplot ─────────────────────────────────────────────────────────────
ax9 = fig.add_subplot(gs[2, 2])
data_age = [df[df["Exited"] == 0]["Age"], df[df["Exited"] == 1]["Age"]]
bp2 = ax9.boxplot(data_age, patch_artist=True,
                  medianprops=dict(color="black", linewidth=2))
for patch, color in zip(bp2["boxes"], colors_main):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
ax9.set_xticklabels(["Not Churned", "Churned"])
ax9.set_ylabel("Age", fontsize=11)
ax9.set_title("Age Distribution by Churn", fontsize=13, fontweight="bold")
ax9.grid(axis="y", alpha=0.3)

# ── 10. Correlation heatmap ────────────────────────────────────────────────────
ax10 = fig.add_subplot(gs[3, :])
corr_matrix = df[numeric_cols].corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="RdYlGn",
            mask=mask, ax=ax10, linewidths=0.5,
            annot_kws={"size": 10}, vmin=-1, vmax=1,
            cbar_kws={"shrink": 0.8})
ax10.set_title("Feature Correlation Heatmap", fontsize=13, fontweight="bold")
ax10.tick_params(axis="x", rotation=30)
ax10.tick_params(axis="y", rotation=0)

fig.suptitle("Bank Customer Churn – Exploratory Data Analysis",
             fontsize=18, fontweight="bold", y=0.99, color="#2C3E50")

out_path = os.path.join(OUTPUT_DIR, "eda_report.png")
plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print(f"\n[Saved] EDA report → {out_path}")

# ── Key insights summary ───────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("KEY INSIGHTS")
print("=" * 60)
print(f"  Overall churn rate      : {churn_pct[1]:.1f}%")
print(f"  Avg age (churned)       : {df[df['Exited']==1]['Age'].mean():.1f}")
print(f"  Avg age (not churned)   : {df[df['Exited']==0]['Age'].mean():.1f}")
print(f"  Germany churn rate      : {geo_churn[geo_churn['Geography']=='Germany']['ChurnRate'].values[0]:.1f}%")
print(f"  Inactive member churn   : {active_churn[active_churn['Status']=='Inactive']['ChurnRate'].values[0]:.1f}%")
print(f"  Active member churn     : {active_churn[active_churn['Status']=='Active']['ChurnRate'].values[0]:.1f}%")
print(f"  3-4 product churn       : extremely high (see chart)")
print(f"  Top corr. with churn    : Age ({corr['Age']:.3f}), "
      f"IsActiveMember ({corr['IsActiveMember']:.3f}), "
      f"Balance ({corr['Balance']:.3f})")
print("\nStep 1 complete. Run step2_preprocessing.py next.")