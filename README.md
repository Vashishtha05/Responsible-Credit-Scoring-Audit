
# Responsible Credit Scoring Audit — Fairness & Explainability

<p align="center">
  <img src="https://img.shields.io/badge/ML-Scikit--Learn%20%7C%20XGBoost-blue?style=for-the-badge">
  <img src="https://img.shields.io/badge/Explainability-SHAP-red?style=for-the-badge">
  <img src="https://img.shields.io/badge/Fairness-Fairlearn-green?style=for-the-badge">
  <img src="https://img.shields.io/badge/VectorSearch-FAISS-orange?style=for-the-badge">
  <img src="https://img.shields.io/badge/LLM-Qwen2.5%3A7b-purple?style=for-the-badge">
</p>
<p align="center">
  A responsible AI audit pipeline for credit scoring — comparing model performance vs. fairness across sensitive attributes using SHAP, FAISS, and a local LLM.
</p>
---

## 📌 Overview

This project audits three ML models trained on the **German Credit Dataset** for fairness violations across age and sex, using industry-standard responsible AI metrics.

The pipeline reveals a critical finding:  **the highest-performing model (XGBoost) violates the EEOC 80% rule on age groups** , making it unsafe for regulated deployment — while the lower-AUC Logistic Regression is the only model that passes all fairness thresholds.

---

## ✨ Features

* Three models trained with identical pipelines (LR, XGBoost, Neural Network)
* Fairness audit across age and sex — DPD, EOD, Disparate Impact Ratio
* SHAP explainability with proxy variable detection
* FAISS index on SHAP vectors for case-based auditability
* Auto-generated audit report using Qwen2.5:7b (fully local, no API key needed)
* Plots: SHAP beeswarm, feature importance comparison, per-group analysis

---

## 📐 Fairness Metrics Used

| Metric                  | Formula | Threshold     |
| ----------------------- | ------- | ------------- |
| Demographic Parity Diff |         | P(ŷ=1        |
| Equalized Odds Diff     | max(    | TPR gap       |
| Disparate Impact Ratio  | P(ŷ=1  | A=0) / P(ŷ=1 |

---

## ⚙️ Tech Stack

| Technology                    | Usage                                   |
| ----------------------------- | --------------------------------------- |
| Python                        | Core development                        |
| Scikit-Learn                  | Logistic Regression + Neural Network    |
| XGBoost                       | Gradient boosted classifier             |
| SHAP                          | Feature-level explainability            |
| Fairlearn                     | Fairness metric computation             |
| FAISS                         | SHAP vector similarity search for audit |
| Qwen2.5:7b (Ollama)           | Local LLM audit report generation       |
| Pandas / Matplotlib / Seaborn | Data processing and visualization       |

---

## 🚀 Getting Started

### 1️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 2️⃣ Start Ollama (for audit report generation)

```bash
ollama serve
ollama pull qwen2.5:7b
```

### 3️⃣ Run the Pipeline

```bash
python main.py
```

---

## 🖥️ How It Works

1. German Credit Dataset is auto-downloaded from UCI ML Repository (1,000 samples, 20 features)
2. Sensitive attributes extracted — age (median split: younger/older) and sex (from personal_status)
3. Three models trained with 5-fold stratified cross-validation
4. Fairness audit runs across all models — flags violations against regulatory thresholds
5. SHAP values computed per model — proxy variable detection identifies features that correlate with sensitive attributes
6. FAISS index built on SHAP vectors — enables "find similar past decisions" for audit queries
7. Qwen2.5:7b generates a plain-English compliance audit report

---

## 🔍 Key Finding

> XGBoost achieves the highest F1 (0.80) but shows a Disparate Impact Ratio of **0.75 on age groups** — violating the EEOC 80% rule. Logistic Regression, while lower in F1, passes all fairness thresholds and is the only model appropriate for regulated deployment. This performance-fairness tension is the central challenge of responsible AI in financial services.

---

## 📁 Project Structure

```
p1-credit-audit/
├── data/
│   └── loader.py                   # German Credit loader + sensitive attribute extraction
├── models/
│   └── trainer.py                  # LR, XGBoost, NN with stratified CV + calibration
├── evaluation/
│   └── fairness_auditor.py         # DPD, EOD, DIR across age + sex groups
├── explainability/
│   └── shap_engine.py              # SHAP + proxy detection + FAISS case retrieval
├── reports/
│   └── report_generator.py         # Qwen2.5:7b audit report generator
└── main.py                         # End-to-end pipeline
```

---

## 📄 Notes

* Dataset auto-downloads via `ucimlrepo` — no manual download needed
* Ollama must be running locally for audit report generation (pipeline completes without it)
* FAISS index persists to `reports/shap_faiss.index` for repeated audit queries
* All fairness thresholds follow EEOC guidelines and standard responsible AI literature

---

## 👨‍💻 Author

**Vashishtha Verma**

* 🤖 Machine Learning & Generative AI
* 🧠 Agentic AI Systems
* 💻 Software Engineering & DSA
