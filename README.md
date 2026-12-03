# E-Commerce Customer Churn Prediction & Analytics Dashboard

> **Live Demo:** [Open App on Streamlit Community Cloud](https://ecommerce-churn-analytics.streamlit.app)

---

## Overview & Business Objective

In the competitive e-commerce sector, acquiring a new customer is significantly more expensive than retaining an existing one. Identifying customers who are at high risk of churning (**`Churn = 1`**) enables marketing and customer success teams to intervene proactively with targeted retention offers, cashback incentives, and timely complaint resolution.

This project delivers an end-to-end supervised classification workflow and interactive analytics dashboard built with **Streamlit** and **Scikit-learn**. It pairs a leakage-free **Random Forest** machine learning pipeline with a cohesive **iOS Liquid Glass (Glassmorphism)** interface—featuring a floating pill navigation bar, frosted-glass KPI cards, styled tables, and color-harmonized visualizations—so both technical and business stakeholders can explore customer behavior and generate live churn predictions.

---

## Dashboard Architecture (6 Interactive Modules)

1. **Data Overview** — Executive 4-KPI summary (`5,630` total customers, `16.8%` churn rate, `10.2 mos` average tenure, `$177.22` average cashback), business problem cards, dataset preview, target balance visualization, data types, and summary statistics.
2. **Data Visualization** — Exploratory charts comparing retained (`0`) vs. churned (`1`) customers, including a **Tenure Box Plot**, **Cashback Amount Histogram**, and an **Interactive Scatter Plot** with dynamic X/Y feature selectors and structured 3-column insight cards.
3. **Data Pre-processing** — Missing value detection and median imputation comparison, One-Hot Encoding (`drop_first=True`) across 5 categorical features (`PreferredLoginDevice`, `PreferredPaymentMode`, `Gender`, `PreferedOrderCat`, `MaritalStatus`) with before/after column summaries, a numeric **Correlation Heatmap**, feature scale assessment, and an explicit **Data Leakage Note**.
4. **Feature Importance** — Training-set-only Random Forest feature importance (Mean Decrease in Impurity) presented as a ranked Top-15 table, horizontal bar chart, and EDA-aligned interpretation cards highlighting key predictors (`Tenure`, `CashbackAmount`, `Complain`, `WarehouseToHome`).
5. **Classification Model** — Stratified 80/20 train-test split overview, rationale for selecting **Random Forest**, a 3-step breakdown of the leakage-free `scikit-learn Pipeline`, test-set evaluation metrics, and a **Confusion Matrix** heatmap.
6. **Make a Prediction** — Live 3-column Liquid Glass prediction form covering all 18 customer attributes (with human-readable labels, sliders, dropdowns, and numeric inputs) that returns real-time churn classification, predicted probability with a progress indicator, and held-out test reliability metrics.

---

## Machine Learning Pipeline & Performance

To prevent **data leakage**, all preprocessing transformers are encapsulated inside a single `scikit-learn` `Pipeline` (`ColumnTransformer`) and fitted **exclusively on the training split (`X_train`, `y_train`)**:

- **Train / Test Split:** 80% Train (`4,504` rows) / 20% Test (`1,126` rows) with `test_size=0.2`, `random_state=42`, and `stratify=y` to preserve the original class distribution.
- **Numeric Branch:** `SimpleImputer(strategy="median")` — robust against skewed distributions and extreme outliers.
- **Categorical Branch:** `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore")` — safely encodes categorical features without failing on unseen categories.
- **Classifier:** `RandomForestClassifier(n_estimators=100, random_state=42)`.
- **Why Feature Scaling Is Omitted:** Although numeric features span different ranges (e.g., `CashbackAmount` vs. `HourSpendOnApp`), Random Forest splits on feature thresholds and is invariant to monotonic feature scaling, making normalization or standardization unnecessary (unlike distance-based models such as kNN).

### Test Set Evaluation (20% Stratified Hold-Out)

| Metric | Value |
|---|---|
| **Test Accuracy** | **97.51%** |
| **Test Error Rate** | **2.49%** |
| **Training Samples** | 4,504 |
| **Test Samples** | 1,126 |

---

## Tech Stack

- **Language:** Python 3
- **Web Framework & UI:** Streamlit (custom CSS Liquid Glass / Glassmorphism styling & `.streamlit/config.toml`)
- **Machine Learning:** Scikit-learn (`Pipeline`, `ColumnTransformer`, `SimpleImputer`, `OneHotEncoder`, `RandomForestClassifier`)
- **Data Processing:** Pandas, NumPy, OpenPyXL
- **Visualization:** Matplotlib, Seaborn

---

## Local Installation & Usage

```bash
# 1. Clone the repository
git clone https://github.com/zhevadpal-dev/pds-streamlit-proje.git
cd pds-streamlit-proje

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the Streamlit application
streamlit run app.py
```

The application will open locally at `http://localhost:8501`.

---

## References

- **Dataset:** Verma, A. (2020). *E-Commerce Customer Churn Dataset*. Kaggle. Available at: [https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction](https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction)
- **Scikit-learn:** Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, E. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research (JMLR), 12, 2825–2830.
- **Streamlit Documentation:** [https://docs.streamlit.io/](https://docs.streamlit.io/)

---

## AI Use Statement

AI-assisted tools were used strictly as a supplementary aid for front-end UI/CSS refinement (Glassmorphism styling, layout spacing, and color palette alignment) and documentation formatting. All exploratory data analysis, preprocessing design, leakage-free machine learning pipeline architecture, model evaluation, and analytical interpretations were independently designed, implemented, and verified by the project author.
