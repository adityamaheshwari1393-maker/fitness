# FitLife India — ML Pipeline

## Contents
```
fitlife_ml_package/
├── fitlife_ml_pipeline.py        ← Main ML script (run this)
├── fitlife_india_survey_2000.csv ← Synthetic dataset (2000 respondents, 46 cols)
├── requirements.txt              ← Python dependencies
└── README.md                     ← This file
```

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the full pipeline
```bash
python fitlife_ml_pipeline.py
```

### 3. Outputs generated in `./outputs/`
| File | Description |
|------|-------------|
| `classification_results.csv` | Accuracy, AUC, CV scores for all 4 classifiers |
| `feature_importance_classification.csv` | RF feature importances for intent prediction |
| `cluster_profiles.csv` | Mean WTP, income, intent rate per cluster |
| `cluster_assignments.csv` | Each respondent's cluster label + PCA coords |
| `cluster_persona_crosstab.csv` | Cluster vs. true persona validation matrix |
| `regression_results.csv` | R², MAE, RMSE for all 4 regression models |
| `feature_importance_regression.csv` | RF feature importances for WTP prediction |
| `association_rules.csv` | All ARM rules sorted by lift |
| `ml_summary.json` | Master JSON with all results |

---

## Algorithms

### 1. Classification — predict subscription intent
- **Target**: `Q38_intent_binary` (0 = Not interested, 1 = Interested)
- **Models**: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting
- **Key features**: income, psychographic stage, current spend, health identity, city tier

### 2. Clustering — discover customer segments
- **Algorithm**: K-Means (k=5)
- **Validation**: Silhouette score + cross-tab vs. true persona labels
- **Viz**: PCA 2D projection (pca1, pca2 columns in cluster_assignments.csv)

### 3. Regression — predict willingness to pay
- **Target**: `WTP_numeric` (log-transformed → `log_wtp`)
- **Models**: Linear, Ridge, Random Forest, Gradient Boosting
- **Note**: Inverse-transform predictions with `np.expm1()` to get ₹ values

### 4. Association Rule Mining — find product/lifestyle baskets
- **Basket columns**: supplements, workout types, health conditions, products, food habits, goals, diet type
- **Parameters**: min_support=8%, min_confidence=45%
- **Output**: antecedent → consequent with support%, confidence%, lift

---

## Dataset Column Reference

| Column | Type | Description |
|--------|------|-------------|
| `Q38_intent_binary` | int (0/1) | **Classification target** |
| `WTP_numeric` | float | **Regression target** (₹/month) |
| `persona_label` | str | Ground-truth cluster label (A–E) — drop before unsupervised learning |
| `is_outlier_flag` | int (0/1) | 1 = outlier row — remove before modelling |
| `city_tier` | str | Tier 1 / Tier 2 / Tier 3 |
| `Q24_psychographic_stage` | str | Change-stage (Prochaska model) |
| `Q25_health_identity_score` | int 1–5 | "How much does fitness define you?" |
| `Q31_tech_comfort_score` | int 1–5 | Digital comfort level |

---

## Tuning Tips
- **Classification**: Try `class_weight='balanced'` in RF/LR for better minority-class recall
- **Clustering**: Test k=3 and k=7 — elbow flattens after k=3 but k=5 maps to business personas
- **Regression**: Always log-transform WTP before fitting; inverse-transform with `np.expm1()`
- **ARM**: Lower `MIN_SUPPORT` to 0.05 to find more niche rules; raise `MIN_CONF` to 0.60 for stricter rules

---

## Python Version
Tested on Python 3.9+ | scikit-learn 1.1+
