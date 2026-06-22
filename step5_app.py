"""
Bank Customer Churn Prediction
Step 5: Interactive Streamlit Prediction App
Run with: streamlit run step5_app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Bank Churn Predictor",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem; font-weight: 700; color: #2C3E50;
        text-align: center; padding: 1rem 0 0.5rem;
    }
    .subtitle {
        font-size: 1rem; color: #7F8C8D;
        text-align: center; margin-bottom: 2rem;
    }
    .metric-card {
        background: #F8F9FA; border-radius: 12px;
        padding: 1.2rem; text-align: center;
        border: 1px solid #E9ECEF;
    }
    .metric-val {
        font-size: 2rem; font-weight: 700; color: #2C3E50;
    }
    .metric-label {
        font-size: 0.85rem; color: #7F8C8D; margin-top: 0.2rem;
    }
    .churn-high {
        background: #FDEDED; border: 2px solid #E74C3C;
        border-radius: 12px; padding: 1.5rem; text-align: center;
    }
    .churn-low {
        background: #EAFAF1; border: 2px solid #2ECC71;
        border-radius: 12px; padding: 1.5rem; text-align: center;
    }
    .stButton button {
        width: 100%; font-size: 1.1rem; font-weight: 600;
        padding: 0.7rem; border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)

# ── Load model artifacts ───────────────────────────────────────────────────────
MODEL_DIR = "models"

@st.cache_resource
def load_artifacts():
    model        = joblib.load(os.path.join(MODEL_DIR, "best_model.pkl"))
    scaler       = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    le_gender    = joblib.load(os.path.join(MODEL_DIR, "label_encoder_gender.pkl"))
    feature_names= joblib.load(os.path.join(MODEL_DIR, "feature_names.pkl"))
    best_name    = joblib.load(os.path.join(MODEL_DIR, "best_model_name.pkl"))
    return model, scaler, le_gender, feature_names, best_name

model, scaler, le_gender, feature_names, best_name = load_artifacts()

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">🏦 Bank Customer Churn Predictor</div>', unsafe_allow_html=True)
st.markdown(f'<div class="subtitle">Powered by {best_name} · Predict whether a customer will leave the bank</div>', unsafe_allow_html=True)

# ── Sidebar: model info ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📊 About This App")
    st.info(
        "This app predicts the probability that a bank customer will churn "
        "(close their account or leave). Fill in the customer details and click "
        "**Predict Churn** to get an instant risk score."
    )
    st.markdown(f"**Active model:** `{best_name}`")

    st.markdown("---")
    st.markdown("### 📁 Project Steps")
    steps = {
        "1️⃣ EDA":           "step1_eda.py",
        "2️⃣ Preprocessing": "step2_preprocessing.py",
        "3️⃣ Modeling":      "step3_modeling.py",
        "4️⃣ Evaluation":    "step4_evaluation.py",
        "5️⃣ App":           "step5_app.py",
    }
    for label, fname in steps.items():
        st.markdown(f"**{label}** — `{fname}`")

    st.markdown("---")
    st.markdown("### 🔑 Key Churn Drivers")
    st.markdown("""
- 🔴 **Age** – older customers churn more
- 🔴 **Germany** – higher churn region
- 🔴 **3–4 Products** – very high churn
- 🔴 **Inactive members** – ~2× higher churn
- 🟢 **Active members** – lower churn risk
    """)

# ── Input form ─────────────────────────────────────────────────────────────────
st.markdown("## 👤 Customer Details")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("#### Personal Information")
    credit_score = st.slider(
        "Credit Score", min_value=300, max_value=850, value=650,
        help="Customer's credit score (300–850)")
    age = st.slider(
        "Age", min_value=18, max_value=92, value=40,
        help="Customer's age")
    gender = st.selectbox(
        "Gender", options=["Female", "Male"])
    geography = st.selectbox(
        "Country / Geography", options=["France", "Germany", "Spain"])

with col2:
    st.markdown("#### Account Information")
    tenure = st.slider(
        "Tenure (years)", min_value=0, max_value=10, value=5,
        help="How many years the customer has been with the bank")
    balance = st.number_input(
        "Account Balance (€)", min_value=0.0, max_value=300000.0,
        value=75000.0, step=1000.0,
        help="Current account balance")
    estimated_salary = st.number_input(
        "Estimated Salary (€)", min_value=0.0, max_value=250000.0,
        value=60000.0, step=1000.0,
        help="Customer's estimated annual salary")

with col3:
    st.markdown("#### Product & Status")
    num_of_products = st.selectbox(
        "Number of Products", options=[1, 2, 3, 4],
        help="Number of bank products the customer uses")
    has_cr_card = st.radio(
        "Has Credit Card?", options=["Yes", "No"],
        horizontal=True)
    is_active_member = st.radio(
        "Is Active Member?", options=["Yes", "No"],
        horizontal=True)

# ── Predict button ─────────────────────────────────────────────────────────────
st.markdown("---")
predict_col, _ = st.columns([1, 2])
with predict_col:
    predict_btn = st.button("🔮 Predict Churn Risk", type="primary")

# ── Prediction logic ───────────────────────────────────────────────────────────
def build_input(credit_score, age, gender, geography,
                tenure, balance, num_of_products,
                has_cr_card, is_active_member, estimated_salary):
    gender_enc    = le_gender.transform([gender])[0]
    has_cc_int    = 1 if has_cr_card    == "Yes" else 0
    is_active_int = 1 if is_active_member == "Yes" else 0

    row = {
        "CreditScore"       : credit_score,
        "Gender"            : gender_enc,
        "Age"               : age,
        "Tenure"            : tenure,
        "Balance"           : balance,
        "NumOfProducts"     : num_of_products,
        "HasCrCard"         : has_cc_int,
        "IsActiveMember"    : is_active_int,
        "EstimatedSalary"   : estimated_salary,
        "Geography_France"  : 1 if geography == "France"  else 0,
        "Geography_Germany" : 1 if geography == "Germany" else 0,
        "Geography_Spain"   : 1 if geography == "Spain"   else 0,
    }

    df_input = pd.DataFrame([row])
    # Align to training feature order
    for col in feature_names:
        if col not in df_input.columns:
            df_input[col] = 0
    df_input = df_input[feature_names]

    df_scaled = pd.DataFrame(
        scaler.transform(df_input), columns=feature_names)
    return df_scaled


def gauge_chart(probability):
    """Draw a simple gauge / speedometer for churn probability."""
    fig, ax = plt.subplots(figsize=(4, 2.5), subplot_kw={"projection": "polar"})
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    # Background arc (grey)
    theta = np.linspace(np.pi, 0, 200)
    ax.fill_between(theta, 0.7, 1.0, color="#E9ECEF", zorder=1)

    # Colored arc based on probability
    color = "#E74C3C" if probability > 0.5 else "#F39C12" if probability > 0.3 else "#2ECC71"
    sweep = np.linspace(np.pi, np.pi - probability * np.pi, 200)
    ax.fill_between(sweep, 0.7, 1.0, color=color, zorder=2)

    # Needle
    angle = np.pi - probability * np.pi
    ax.annotate("", xy=(angle, 0.65), xytext=(np.pi / 2, 0),
                arrowprops=dict(arrowstyle="-|>", color="#2C3E50",
                                lw=2, mutation_scale=15))

    # Centre dot
    ax.plot(np.pi / 2, 0, "o", color="#2C3E50", markersize=8, zorder=5)

    ax.set_ylim(0, 1)
    ax.set_xlim(0, np.pi)
    ax.axis("off")

    pct_text = f"{probability * 100:.1f}%"
    ax.text(np.pi / 2, -0.25, pct_text, ha="center", va="center",
            fontsize=18, fontweight="bold", color=color,
            transform=ax.transData)

    plt.tight_layout(pad=0)
    return fig


if predict_btn:
    df_scaled = build_input(
        credit_score, age, gender, geography,
        tenure, balance, num_of_products,
        has_cr_card, is_active_member, estimated_salary)

    prob       = model.predict_proba(df_scaled)[0][1]
    prediction = model.predict(df_scaled)[0]

    st.markdown("---")
    st.markdown("## 🎯 Prediction Result")

    res_col1, res_col2, res_col3 = st.columns([1, 1, 1])

    with res_col1:
        gauge = gauge_chart(prob)
        st.pyplot(gauge, use_container_width=True)
        plt.close()

    with res_col2:
        if prediction == 1:
            st.markdown(f"""
            <div class="churn-high">
                <div style="font-size:2.5rem">⚠️</div>
                <div style="font-size:1.5rem; font-weight:700; color:#E74C3C; margin:0.5rem 0">
                    HIGH CHURN RISK
                </div>
                <div style="font-size:1rem; color:#555">
                    This customer is likely to leave.<br>
                    Churn probability: <b>{prob*100:.1f}%</b>
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="churn-low">
                <div style="font-size:2.5rem">✅</div>
                <div style="font-size:1.5rem; font-weight:700; color:#2ECC71; margin:0.5rem 0">
                    LOW CHURN RISK
                </div>
                <div style="font-size:1rem; color:#555">
                    This customer is likely to stay.<br>
                    Churn probability: <b>{prob*100:.1f}%</b>
                </div>
            </div>
            """, unsafe_allow_html=True)

    with res_col3:
        risk_label = "🔴 High" if prob > 0.5 else "🟡 Medium" if prob > 0.3 else "🟢 Low"
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.markdown(f'<div class="metric-val">{prob*100:.1f}%</div>'
                    f'<div class="metric-label">Churn Probability</div>',
                    unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        st.metric("Risk Level", risk_label)
        st.metric("Prediction", "Will Churn ⚠️" if prediction == 1 else "Will Stay ✅")
        st.metric("Model", best_name)

    # ── Risk factors breakdown ─────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📋 Customer Risk Factor Summary")

    factors = {
        "Credit Score"     : (credit_score,       "Low risk" if credit_score > 650 else "Moderate risk"),
        "Age"              : (age,                 "Elevated risk" if age > 45 else "Normal"),
        "Geography"        : (geography,           "Higher risk" if geography == "Germany" else "Normal"),
        "Balance"          : (f"€{balance:,.0f}",  "Higher risk" if balance > 0 else "Normal"),
        "Num of Products"  : (num_of_products,     "⚠️ Very high risk" if num_of_products >= 3 else "Normal"),
        "Active Member"    : (is_active_member,    "Normal" if is_active_member == "Yes" else "Higher risk"),
    }

    fac_cols = st.columns(3)
    for idx, (factor, (value, risk)) in enumerate(factors.items()):
        with fac_cols[idx % 3]:
            icon = "🔴" if "high" in risk.lower() else "🟡" if "moderate" in risk.lower() or "elevated" in risk.lower() else "🟢"
            st.markdown(f"""
            <div class="metric-card" style="margin-bottom:0.8rem">
                <div style="font-size:0.8rem; color:#7F8C8D">{factor}</div>
                <div style="font-size:1.1rem; font-weight:600; color:#2C3E50">{value}</div>
                <div style="font-size:0.8rem; margin-top:0.3rem">{icon} {risk}</div>
            </div>
            """, unsafe_allow_html=True)

    # ── Recommendations ────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 💡 Recommended Actions")

    recommendations = []
    if prediction == 1:
        if age > 45:
            recommendations.append("🎯 Offer age-specific premium products or loyalty rewards")
        if geography == "Germany":
            recommendations.append("📍 Engage via Germany-specific retention campaigns")
        if num_of_products >= 3:
            recommendations.append("📦 Review product bundle suitability — too many products correlate with churn")
        if is_active_member == "No":
            recommendations.append("📲 Re-engage with personalised outreach and incentives")
        if balance > 100000:
            recommendations.append("💰 Assign a dedicated relationship manager for high-balance accounts")
        if not recommendations:
            recommendations.append("📞 Schedule a proactive customer satisfaction call")
        recommendations.append("🎁 Consider a personalised retention offer (fee waiver, bonus interest, etc.)")
    else:
        recommendations.append("✅ Customer profile is stable — continue standard engagement")
        recommendations.append("🌱 Opportunity to upsell or cross-sell suitable products")

    for rec in recommendations:
        st.markdown(f"- {rec}")

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:#AEB6BF; font-size:0.85rem'>"
    "Bank Customer Churn Prediction · Built with Python, Scikit-learn, XGBoost & Streamlit"
    "</div>",
    unsafe_allow_html=True,
)