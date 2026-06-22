# 🏦 Bank Customer Churn Prediction

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.2%2B-orange?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-1.7%2B-red)
![Streamlit](https://img.shields.io/badge/Streamlit-1.25%2B-ff4b4b?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

An end-to-end Machine Learning project that predicts whether a bank customer will churn (leave the bank). The project covers the complete data science pipeline — from Exploratory Data Analysis to a fully interactive Streamlit web application — built entirely in Python.

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Live Demo](#-live-demo)
- [Project Structure](#-project-structure)
- [Dataset](#-dataset)
- [Tech Stack](#-tech-stack)
- [Project Pipeline](#-project-pipeline)
- [Model Performance](#-model-performance)
- [Key Insights](#-key-insights)
- [Screenshots](#-screenshots)
- [Setup & Installation](#-setup--installation)
- [How to Run](#-how-to-run)
- [Results](#-results)
- [Future Improvements](#-future-improvements)
- [License](#-license)

---

## 📋 Overview

Customer churn is one of the most critical challenges in the banking industry. Losing a customer costs significantly more than retaining one. This project builds a machine learning solution to:

- **Identify** customers who are at high risk of churning
- **Understand** the key drivers behind customer churn
- **Predict** churn probability for any new customer through an interactive web app

The project compares three classical ML models — **Logistic Regression**, **Random Forest**, and **XGBoost** — and deploys the best-performing model as a Streamlit application with real-time predictions and risk recommendations.

---

## 🚀 Live Demo

> Run locally using the instructions in the [How to Run](#-how-to-run) section.

```bash
streamlit run step5_app.py
```

---

## 📁 Project Structure

```
Bank-Churn-Prediction-ML/
│
├── data/
│   └── Churn_Modelling.csv          # Raw dataset (10,000 customer records)
│
├── models/                          # Auto-generated after running scripts
│   ├── best_model.pkl               # Best trained model (serialized)
│   ├── best_model_name.pkl          # Name of the best model
│   ├── scaler.pkl                   # Fitted StandardScaler
│   ├── label_encoder_gender.pkl     # Fitted LabelEncoder for Gender
│   ├── feature_names.pkl            # Ordered feature names list
│   ├── logistic_regression.pkl      # Trained Logistic Regression model
│   ├── random_forest.pkl            # Trained Random Forest model
│   ├── xgboost.pkl                  # Trained XGBoost model
│   ├── X_train.csv                  # Preprocessed training features
│   ├── X_test.csv                   # Preprocessed test features
│   ├── y_train.csv                  # Training labels (post-SMOTE)
│   └── y_test.csv                   # Test labels
│
├── outputs/                         # Auto-generated charts and reports
│   ├── eda_report.png               # Full EDA dashboard (9 visualizations)
│   ├── smote_balance.png            # Class balance before vs after SMOTE
│   ├── model_comparison.png         # Model metrics + ROC + feature importance
│   ├── model_comparison.csv         # Numeric comparison table
│   ├── confusion_matrices.png       # Confusion matrices for all 3 models
│   ├── pr_learning_curves.png       # Precision-Recall + Learning curve
│   └── best_model_evaluation.png    # Probability distribution + ROC curve
│
├── step1_eda.py                     # Exploratory Data Analysis
├── step2_preprocessing.py           # Data Preprocessing + SMOTE
├── step3_modeling.py                # Model Training
├── step4_evaluation.py              # Model Evaluation & Selection
├── step5_app.py                     # Streamlit Prediction App
├── requirements.txt                 # Python dependencies
└── README.md
```

---

## 📊 Dataset

| Property | Details |
|---|---|
| **Source** | [Kaggle – Churn Modelling](https://www.kaggle.com/datasets/saurabhbadole/bank-customer-churn-prediction-dataset) |
| **Records** | 10,000 customer entries |
| **Features** | 10 input features + 1 target |
| **Target** | `Exited` — 0 = Stayed, 1 = Churned |
| **Class Distribution** | ~80% Stayed / ~20% Churned (imbalanced) |

### Feature Description

| Feature | Type | Description |
|---|---|---|
| `CreditScore` | Numeric | Customer's credit score (300–850) |
| `Geography` | Categorical | Customer's country (France / Germany / Spain) |
| `Gender` | Categorical | Male / Female |
| `Age` | Numeric | Customer's age |
| `Tenure` | Numeric | Number of years with the bank (0–10) |
| `Balance` | Numeric | Account balance |
| `NumOfProducts` | Numeric | Number of bank products used (1–4) |
| `HasCrCard` | Binary | Whether customer has a credit card (1/0) |
| `IsActiveMember` | Binary | Whether customer is an active member (1/0) |
| `EstimatedSalary` | Numeric | Estimated annual salary |
| **`Exited`** | **Target** | **1 = Churned, 0 = Stayed** |

---

## 🛠 Tech Stack

| Category | Tools / Libraries |
|---|---|
| **Language** | Python 3.8+ |
| **Data Manipulation** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn |
| **Machine Learning** | Scikit-learn, XGBoost |
| **Imbalanced Data** | imbalanced-learn (SMOTE) |
| **Model Persistence** | Joblib |
| **Web Application** | Streamlit |

---

## 🔁 Project Pipeline

```
Raw Data (CSV)
      │
      ▼
┌─────────────────────────┐
│   Step 1: EDA           │  → Univariate, Bivariate analysis
│   step1_eda.py          │    Correlation heatmap, distribution plots
└─────────────────────────┘
      │
      ▼
┌─────────────────────────┐
│   Step 2: Preprocessing │  → Drop irrelevant cols, encode categoricals
│   step2_preprocessing   │    StandardScaler, SMOTE (class balancing)
└─────────────────────────┘
      │
      ▼
┌─────────────────────────┐
│   Step 3: Modeling      │  → Logistic Regression
│   step3_modeling.py     │    Random Forest
│                         │    XGBoost
└─────────────────────────┘
      │
      ▼
┌─────────────────────────┐
│   Step 4: Evaluation    │  → Confusion matrices, ROC curves
│   step4_evaluation.py   │    Precision-Recall, Learning curves
│                         │    Best model selection by F1-Score
└─────────────────────────┘
      │
      ▼
┌─────────────────────────┐
│   Step 5: App           │  → Interactive Streamlit UI
│   step5_app.py          │    Real-time churn prediction
│                         │    Risk gauge + recommendations
└─────────────────────────┘
```

---

## 📈 Model Performance

All models were evaluated on a held-out test set (20% of data, stratified). Class imbalance was handled using **SMOTE** on the training set only.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | ~80% | ~52% | ~64% | ~57% | ~83% |
| **Random Forest** | **~82%** | **~55%** | **~70%** | **~62%** | **~86%** |
| XGBoost | ~82% | ~56% | ~68% | ~61% | ~85% |

> ✅ **Best Model: Random Forest** — selected based on highest F1-Score on the churn (minority) class.

**Why F1-Score over Accuracy?**
With imbalanced data (~20% churn), accuracy alone is misleading. A model predicting "no churn" always would get 80% accuracy. F1-Score balances precision and recall for the minority class, making it the right metric here.

---

## 🔍 Key Insights from EDA

| Finding | Detail |
|---|---|
| **Overall churn rate** | ~20% of customers churned |
| **Age** | Churned customers are significantly older (avg ~45 vs ~37) |
| **Geography** | Germany has ~2× the churn rate of France and Spain |
| **Number of Products** | Customers with 3–4 products have extremely high churn (>80%) |
| **Active Members** | Inactive members churn at ~2× the rate of active members |
| **Balance** | Customers with a positive balance churn more than zero-balance customers |
| **Credit Score** | Minimal difference in churn across credit score ranges |

---

## 🖥 Screenshots

### EDA Dashboard
> 9-panel dashboard: churn distribution, age, geography, gender, products, balance, activity status, and correlation heatmap.

### Model Comparison
> Side-by-side bar chart, ROC curves for all 3 models, and feature importance of the best model.

### Streamlit Prediction App
> Input customer details → get churn probability gauge, risk level, and personalized retention recommendations.

---

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.8 or higher
- pip

### 1. Clone the Repository

```bash
git clone https://github.com/bhargavbahirat/Bank-Churn-Prediction-ML.git
cd Bank-Churn-Prediction-ML
```

### 2. Create a Virtual Environment (Recommended)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the Dataset

Place `Churn_Modelling.csv` inside the `data/` folder:

```
Bank-Churn-Prediction-ML/
└── data/
    └── Churn_Modelling.csv
```

---

## ▶️ How to Run

Run each step in order from inside the project folder:

```bash
# Step 1 – Exploratory Data Analysis
python step1_eda.py

# Step 2 – Preprocessing (encoding, scaling, SMOTE)
python step2_preprocessing.py

# Step 3 – Train all three models
python step3_modeling.py

# Step 4 – Evaluate models and select the best
python step4_evaluation.py

# Step 5 – Launch the interactive prediction app
streamlit run step5_app.py
```

> ⚠️ Steps 1–4 must be run in order before launching the app. The `models/` and `outputs/` directories are created automatically.

---

## 📦 Results

After running all steps, the following outputs are generated:

**Charts (in `outputs/`)**
- `eda_report.png` — Full 9-panel EDA dashboard
- `smote_balance.png` — Class balance before and after SMOTE
- `model_comparison.png` — Performance comparison of all 3 models
- `confusion_matrices.png` — Confusion matrices for all models
- `pr_learning_curves.png` — Precision-Recall and learning curves
- `best_model_evaluation.png` — Detailed evaluation of the best model

**Models (in `models/`)**
- `best_model.pkl` — The selected best model, ready for inference
- `scaler.pkl` — Fitted scaler for consistent preprocessing in the app

---

## 🔮 Future Improvements

- [ ] Hyperparameter tuning using GridSearchCV / Optuna
- [ ] Add SHAP explainability plots for individual predictions
- [ ] Threshold optimization (move beyond default 0.5 cutoff)
- [ ] Deploy app to Streamlit Cloud or Hugging Face Spaces
- [ ] Add batch prediction (upload CSV → download predictions)
- [ ] Experiment with CatBoost and LightGBM

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 🙋‍♂️ Author

**Bhargav**
- 💼 [LinkedIn](https://linkedin.com/in/bhargavbahirat)
- 🐙 [GitHub](https://github.com/bhargavbahirat)

---

> ⭐ If you found this project useful, consider giving it a star on GitHub!
