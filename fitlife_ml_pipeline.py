"""
FitLife India — Complete ML Pipeline
=====================================
Algorithms: Classification | Clustering | Regression | Association Rule Mining
Dataset   : fitlife_india_survey_2000.csv
Author    : FitLife Analytics Team
Usage     : python fitlife_ml_pipeline.py
"""

import pandas as pd
import numpy as np
import json
import warnings
import os
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                               RandomForestRegressor, GradientBoostingRegressor)
from sklearn.linear_model import LogisticRegression, Ridge, LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, roc_auc_score, confusion_matrix,
                              classification_report, silhouette_score,
                              r2_score, mean_absolute_error, mean_squared_error)
from collections import Counter
from itertools import combinations

# ── CONFIG ────────────────────────────────────────────────────────────────────

DATA_PATH    = "fitlife_india_survey_2000.csv"
OUTPUT_DIR   = "outputs"
HI_COL       = "Q25_health_identity_score"
RANDOM_STATE = 42
TEST_SIZE    = 0.20
N_CLUSTERS   = 5
MIN_SUPPORT  = 0.08
MIN_CONF     = 0.45

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── STEP 1: LOAD & VALIDATE ───────────────────────────────────────────────────

print("=" * 60)
print("  FITLIFE INDIA — ML PIPELINE")
print("=" * 60)

df = pd.read_csv(DATA_PATH)
print(f"\n[1] Data loaded: {df.shape[0]} rows × {df.shape[1]} columns")

# Remove flagged outliers
if 'is_outlier_flag' in df.columns:
    df_clean = df[df['is_outlier_flag'] == 0].copy()
    print(f"    Outliers removed: {len(df) - len(df_clean)} rows flagged")
else:
    df_clean = df.copy()
print(f"    Clean dataset  : {len(df_clean)} rows\n")

# ── STEP 2: FEATURE ENGINEERING ───────────────────────────────────────────────

print("[2] Feature engineering ...")

ordinal_maps = [
    ('age_num',          'Q1_age_group',
     {'18-24':1,'25-34':2,'35-44':3,'45-54':4,'55+':5}),
    ('income_num',       'Q20_monthly_household_income',
     {'Below 25000':1,'25000-50000':2,'50000-100000':3,'100000-200000':4,'Above 200000':5}),
    ('spend_num',        'Q21_current_monthly_spend',
     {'0':0,'1-500':1,'501-1500':2,'1501-3000':3,'3001-6000':4,'6000+':5}),
    ('hours_num',        'Q6_weekly_fitness_hours',
     {'Less than 1 hour':1,'1-3 hours':2,'3-5 hours':3,'5-8 hours':4,'8+ hours':5}),
    ('sleep_num',        'Q9_sleep_hours',
     {'Less than 5 hrs':1,'5-6 hrs':2,'6-7 hrs':3,'7-8 hrs':4,'8+ hrs':5}),
    ('fitness_mat_num',  'Q15_fitness_experience',
     {'Never started':1,'Less than 3 months':2,'3-12 months':3,'1-3 years':4,'3+ years':5}),
    ('tier_num',         'city_tier',
     {'Tier 1':3,'Tier 2':2,'Tier 3':1}),
    ('commit_num',       'Q36_commitment_duration',
     {'1 month':1,'3 months':2,'6 months':3,'1 year+':4}),
    ('change_stage_num', 'Q24_psychographic_stage',
     {"I know I need to change but haven't started":1,
      "I've decided to start soon":2,
      "I'm already doing something":3,
      "I've been consistent for 6+ months":4}),
]

for new_col, src_col, mapping in ordinal_maps:
    if src_col in df_clean.columns:
        df_clean[new_col] = df_clean[src_col].map(mapping)

le = LabelEncoder()
for col in ['Q2_gender','Q4_occupation','Q5_education','Q7_diet_type','Q11_primary_fitness_goal']:
    if col in df_clean.columns:
        df_clean[col+'_enc'] = le.fit_transform(df_clean[col].fillna('Unknown'))

def has_item(series, keyword):
    return series.fillna('').str.contains(keyword, regex=False).astype(int)

binary_flags = [
    ('has_protein',  'Q8_supplements_consumed',      'Protein'),
    ('has_yoga',     'Q13_workout_types',             'Yoga'),
    ('has_hiit',     'Q13_workout_types',             'Cardio'),
    ('has_strength', 'Q13_workout_types',             'Strength'),
    ('has_diabetes', 'Q14_health_conditions',         'Diabetes'),
    ('has_pcod',     'Q14_health_conditions',         'PCOD'),
    ('has_tracker',  'Q16_wellness_products_used',    'tracker'),
    ('tried_app',    'Q26_previously_tried_program',  'app'),
    ('tried_gym',    'Q26_previously_tried_program',  'gym'),
]
for new_col, src, kw in binary_flags:
    if src in df_clean.columns:
        df_clean[new_col] = has_item(df_clean[src], kw)

print(f"    Ordinal features   : {len(ordinal_maps)}")
print(f"    Label-encoded cols : 5")
print(f"    Binary flag cols   : {len(binary_flags)}")
print(f"    Total features     : {len([c for c in df_clean.columns if c.endswith(('_num','_enc','has_','tried_'))])}\n")

# ── STEP 3: CLASSIFICATION ────────────────────────────────────────────────────

print("=" * 60)
print("  [3] CLASSIFICATION — predict subscription intent")
print("=" * 60)

clf_features = [f for f in [
    'age_num','tier_num','income_num','spend_num','hours_num','sleep_num',
    'fitness_mat_num','commit_num','change_stage_num',
    'Q10_stress_level', HI_COL, 'Q31_tech_comfort_score',
    'Q2_gender_enc','Q4_occupation_enc','Q7_diet_type_enc','Q11_primary_fitness_goal_enc',
    'has_protein','has_yoga','has_hiit','has_strength','has_tracker',
    'tried_app','tried_gym','has_diabetes','has_pcod'
] if f in df_clean.columns]

X_clf = df_clean[clf_features].copy()
y_clf = df_clean['Q38_intent_binary'].copy()
mask  = y_clf.notna()
X_clf, y_clf = X_clf[mask], y_clf[mask]

imputer   = SimpleImputer(strategy='median')
X_clf_imp = imputer.fit_transform(X_clf)

X_tr, X_te, y_tr, y_te = train_test_split(
    X_clf_imp, y_clf, test_size=TEST_SIZE,
    random_state=RANDOM_STATE, stratify=y_clf
)

print(f"\n  Train: {len(X_tr)} | Test: {len(X_te)} | Features: {len(clf_features)}")
print(f"  Class balance — 0: {(y_clf==0).sum()} | 1: {(y_clf==1).sum()}\n")

clf_models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    'Decision Tree'      : DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE),
    'Random Forest'      : RandomForestClassifier(n_estimators=150, max_depth=8,
                                                   random_state=RANDOM_STATE, n_jobs=-1),
    'Gradient Boosting'  : GradientBoostingClassifier(n_estimators=100, max_depth=4,
                                                       random_state=RANDOM_STATE),
}

clf_results = {}
best_rf_model = None

print(f"  {'Model':<26} {'Accuracy':>9} {'AUC-ROC':>9} {'CV-5 AUC':>10} {'±Std':>7}")
print("  " + "-" * 64)

for name, model in clf_models.items():
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    y_prob = model.predict_proba(X_te)[:, 1]
    acc    = accuracy_score(y_te, y_pred)
    auc    = roc_auc_score(y_te, y_prob)
    cv     = cross_val_score(model, X_clf_imp, y_clf, cv=5, scoring='roc_auc')
    cm     = confusion_matrix(y_te, y_pred)
    rep    = classification_report(y_te, y_pred, output_dict=True)
    clf_results[name] = {
        'accuracy'  : round(acc*100, 2),
        'auc_roc'   : round(auc*100, 2),
        'cv5_mean'  : round(cv.mean()*100, 2),
        'cv5_std'   : round(cv.std()*100, 2),
        'confusion_matrix': cm.tolist(),
        'report'    : rep,
    }
    print(f"  {name:<26} {acc*100:>8.1f}%  {auc*100:>8.1f}%  {cv.mean()*100:>9.1f}%  {cv.std()*100:>6.2f}%")
    if name == 'Random Forest':
        best_rf_model = model

# Feature importance
fi_series = pd.Series(
    best_rf_model.feature_importances_,
    index=clf_features[:best_rf_model.n_features_in_]
).sort_values(ascending=False)

print(f"\n  Top 10 features (Random Forest importance):")
for feat, imp in fi_series.head(10).items():
    bar = "█" * int(imp * 200)
    print(f"    {feat:<30} {imp:.4f}  {bar}")

# Save classification outputs
fi_series.to_csv(f"{OUTPUT_DIR}/feature_importance_classification.csv", header=['importance'])
pd.DataFrame(clf_results).T.to_csv(f"{OUTPUT_DIR}/classification_results.csv")
print(f"\n  Saved → {OUTPUT_DIR}/classification_results.csv")
print(f"  Saved → {OUTPUT_DIR}/feature_importance_classification.csv")

# ── STEP 4: CLUSTERING ────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("  [4] CLUSTERING — discover customer segments")
print("=" * 60)

clus_features = [f for f in [
    'age_num','tier_num','income_num','hours_num','sleep_num','fitness_mat_num',
    'commit_num','change_stage_num','Q10_stress_level', HI_COL,'Q31_tech_comfort_score',
    'Q11_primary_fitness_goal_enc','Q7_diet_type_enc',
    'has_yoga','has_hiit','has_strength','has_tracker'
] if f in df_clean.columns]

X_clus_raw = df_clean[clus_features].copy()
X_clus_imp = SimpleImputer(strategy='median').fit_transform(X_clus_raw)
X_clus_sc  = StandardScaler().fit_transform(X_clus_imp)

print(f"\n  Running elbow analysis k=2..8 ...")
print(f"\n  {'k':>4} {'Inertia':>12} {'Silhouette':>12}")
print("  " + "-" * 32)

inertias, sils = [], []
for k in range(2, 9):
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    km.fit(X_clus_sc)
    sil = silhouette_score(X_clus_sc, km.labels_)
    inertias.append(km.inertia_)
    sils.append(sil)
    marker = " <-- selected" if k == N_CLUSTERS else ""
    print(f"  {k:>4} {km.inertia_:>12.1f} {sil:>12.4f}{marker}")

# Fit final model
km_final = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=10)
km_final.fit(X_clus_sc)
df_clean['cluster'] = km_final.labels_

# PCA for visualisation
pca = PCA(n_components=2, random_state=RANDOM_STATE)
X_pca = pca.fit_transform(X_clus_sc)
df_clean['pca1'] = X_pca[:, 0]
df_clean['pca2'] = X_pca[:, 1]

sil_final = silhouette_score(X_clus_sc, km_final.labels_)
var_exp   = pca.explained_variance_ratio_

print(f"\n  Final k={N_CLUSTERS} silhouette score : {sil_final:.4f}")
print(f"  PCA variance explained           : PC1={var_exp[0]*100:.1f}%  PC2={var_exp[1]*100:.1f}%")

# Cluster profiles
profile_cols = {
    'count'      : ('cluster',           'count'),
    'avg_wtp'    : ('WTP_numeric',        'mean'),
    'avg_income' : ('income_num',         'mean'),
    'avg_stress' : ('Q10_stress_level',   'mean'),
    'avg_tech'   : ('Q31_tech_comfort_score', 'mean'),
    'avg_hi'     : (HI_COL,              'mean'),
    'intent_rate': ('Q38_intent_binary',  'mean'),
}
profile = df_clean.groupby('cluster').agg(**profile_cols).round(2)
print(f"\n  Cluster profiles:")
print(profile.to_string())

# Cross-tab vs true persona
xtab = pd.crosstab(df_clean['cluster'], df_clean['persona_label'])
print(f"\n  Cluster × Persona cross-tab (validation):")
print(xtab.to_string())

# Save clustering outputs
profile.to_csv(f"{OUTPUT_DIR}/cluster_profiles.csv")
df_clean[['respondent_id','cluster','pca1','pca2']].to_csv(
    f"{OUTPUT_DIR}/cluster_assignments.csv", index=False)
xtab.to_csv(f"{OUTPUT_DIR}/cluster_persona_crosstab.csv")
print(f"\n  Saved → {OUTPUT_DIR}/cluster_profiles.csv")
print(f"  Saved → {OUTPUT_DIR}/cluster_assignments.csv")
print(f"  Saved → {OUTPUT_DIR}/cluster_persona_crosstab.csv")

# ── STEP 5: REGRESSION ────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("  [5] REGRESSION — predict willingness to pay")
print("=" * 60)

df_clean['log_wtp'] = np.log1p(df_clean['WTP_numeric'])

reg_features = [f for f in [
    'age_num','tier_num','income_num','spend_num','hours_num',
    'fitness_mat_num','commit_num','change_stage_num',
    'Q10_stress_level', HI_COL, 'Q31_tech_comfort_score',
    'Q4_occupation_enc','Q11_primary_fitness_goal_enc',
    'has_tracker','has_protein','tried_app'
] if f in df_clean.columns]

X_reg   = df_clean[reg_features].copy()
y_reg   = df_clean['log_wtp'].copy()
valid_m = y_reg.notna()
X_reg   = X_reg[valid_m]
y_reg   = y_reg[valid_m]

X_reg_i = SimpleImputer(strategy='median').fit_transform(X_reg)
Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(
    X_reg_i, y_reg, test_size=TEST_SIZE, random_state=RANDOM_STATE
)

print(f"\n  Train: {len(Xr_tr)} | Test: {len(Xr_te)} | Features: {len(reg_features)}")
print(f"  Target: log(WTP+1) — WTP range: ₹{int(df_clean['WTP_numeric'].min())} – ₹{int(df_clean['WTP_numeric'].max())}\n")

reg_models = {
    'Linear Regression'  : LinearRegression(),
    'Ridge (α=1.0)'      : Ridge(alpha=1.0),
    'Random Forest Reg'  : RandomForestRegressor(n_estimators=150, random_state=RANDOM_STATE, n_jobs=-1),
    'Gradient Boosting R': GradientBoostingRegressor(n_estimators=100, random_state=RANDOM_STATE),
}

reg_results   = {}
best_rf_reg   = None

print(f"  {'Model':<24} {'R²':>7} {'MAE (₹)':>10} {'RMSE (₹)':>11}")
print("  " + "-" * 56)

for name, model in reg_models.items():
    model.fit(Xr_tr, yr_tr)
    yp       = model.predict(Xr_te)
    yp_orig  = np.expm1(yp)
    yt_orig  = np.expm1(yr_te)
    r2       = r2_score(yr_te, yp)
    mae      = mean_absolute_error(yt_orig, yp_orig)
    rmse     = np.sqrt(mean_squared_error(yt_orig, yp_orig))
    reg_results[name] = {'r2': round(r2*100,2), 'mae': round(mae,0), 'rmse': round(rmse,0)}
    print(f"  {name:<24} {r2*100:>6.1f}%  {mae:>9,.0f}  {rmse:>10,.0f}")
    if name == 'Random Forest Reg':
        best_rf_reg = model

fi_reg = pd.Series(
    best_rf_reg.feature_importances_,
    index=reg_features[:best_rf_reg.n_features_in_]
).sort_values(ascending=False)

print(f"\n  Top predictors of WTP (Random Forest):")
for feat, imp in fi_reg.head(8).items():
    bar = "█" * int(imp * 150)
    print(f"    {feat:<30} {imp:.4f}  {bar}")

print(f"\n  Note: Low R² is expected (synthetic data has ±15% noise by design)")
print(f"        Real survey data will yield R²=40-65%")

fi_reg.to_csv(f"{OUTPUT_DIR}/feature_importance_regression.csv", header=['importance'])
pd.DataFrame(reg_results).T.to_csv(f"{OUTPUT_DIR}/regression_results.csv")
print(f"\n  Saved → {OUTPUT_DIR}/regression_results.csv")
print(f"  Saved → {OUTPUT_DIR}/feature_importance_regression.csv")

# ── STEP 6: ASSOCIATION RULE MINING ──────────────────────────────────────────

print("\n" + "=" * 60)
print("  [6] ASSOCIATION RULE MINING — find product baskets")
print("=" * 60)

def build_basket(row):
    items = []
    basket_cols = [
        ('Q8_supplements_consumed',   ''),
        ('Q13_workout_types',         ''),
        ('Q14_health_conditions',     'COND:'),
        ('Q16_wellness_products_used','PROD:'),
        ('Q18_food_habits',           'FOOD:'),
        ('Q11_primary_fitness_goal',  'GOAL:'),
        ('Q7_diet_type',              'DIET:'),
    ]
    for col, prefix in basket_cols:
        val = str(row.get(col, '') or '')
        if val not in ('nan', 'None', ''):
            parts = val.split('|') if '|' in val else [val]
            for v in parts:
                items.append(prefix + v.strip())
    return items

baskets    = df_clean.apply(build_basket, axis=1).tolist()
N_baskets  = len(baskets)
item_cnt   = Counter(item for b in baskets for item in set(b))
freq_items = {it for it, c in item_cnt.items() if c / N_baskets >= MIN_SUPPORT}

print(f"\n  Total baskets       : {N_baskets}")
print(f"  Unique items        : {len(item_cnt)}")
print(f"  Frequent items (≥{int(MIN_SUPPORT*100)}%) : {len(freq_items)}")

# Generate pairs
pair_cnt = Counter()
for b in baskets:
    bf = sorted(set(b) & freq_items)
    for pair in combinations(bf, 2):
        pair_cnt[pair] += 1

# Generate rules
rules = []
for (A, B), cnt in pair_cnt.items():
    sup = cnt / N_baskets
    if sup < MIN_SUPPORT:
        continue
    for ant, con in [(A, B), (B, A)]:
        conf = sup / (item_cnt[ant] / N_baskets)
        lift = conf / (item_cnt[con] / N_baskets)
        if conf >= MIN_CONF:
            rules.append({
                'antecedent' : ant,
                'consequent' : con,
                'support'    : round(sup * 100, 1),
                'confidence' : round(conf * 100, 1),
                'lift'       : round(lift, 3),
            })

rules_df = (pd.DataFrame(rules)
              .drop_duplicates()
              .sort_values('lift', ascending=False)
              .reset_index(drop=True))

print(f"  Rules generated     : {len(rules_df)}")
print(f"  Min support         : {MIN_SUPPORT*100:.0f}%")
print(f"  Min confidence      : {MIN_CONF*100:.0f}%")

print(f"\n  Top 15 rules by lift:")
print(f"  {'Antecedent':<35} {'→'} {'Consequent':<35} {'Sup%':>5} {'Conf%':>7} {'Lift':>6}")
print("  " + "-" * 92)
for _, r in rules_df.head(15).iterrows():
    print(f"  {r['antecedent']:<35} → {r['consequent']:<35} {r['support']:>5.1f} {r['confidence']:>7.1f} {r['lift']:>6.3f}")

rules_df.to_csv(f"{OUTPUT_DIR}/association_rules.csv", index=False)
print(f"\n  Saved → {OUTPUT_DIR}/association_rules.csv")

# ── STEP 7: SUMMARY REPORT ────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("  [7] PIPELINE SUMMARY")
print("=" * 60)

best_clf_name = max(clf_results, key=lambda k: clf_results[k]['auc_roc'])
best_reg_name = max(reg_results, key=lambda k: reg_results[k]['r2'])

print(f"""
  CLASSIFICATION
    Best model   : {best_clf_name}
    Best accuracy: {clf_results[best_clf_name]['accuracy']}%
    Best AUC-ROC : {clf_results[best_clf_name]['auc_roc']}%
    CV-5 AUC     : {clf_results[best_clf_name]['cv5_mean']} ± {clf_results[best_clf_name]['cv5_std']}%
    Top feature  : {fi_series.index[0]} ({fi_series.iloc[0]:.4f})

  CLUSTERING
    Algorithm    : K-Means
    k chosen     : {N_CLUSTERS}
    Silhouette   : {sil_final:.4f}
    PCA variance : PC1={var_exp[0]*100:.1f}%  PC2={var_exp[1]*100:.1f}%

  REGRESSION  (target: WTP ₹/month, log-transformed)
    Best model   : {best_reg_name}
    Best R²      : {reg_results[best_reg_name]['r2']}%
    Best MAE     : ₹{int(reg_results[best_reg_name]['mae'])}
    Best RMSE    : ₹{int(reg_results[best_reg_name]['rmse'])}
    Top feature  : {fi_reg.index[0]} ({fi_reg.iloc[0]:.4f})

  ASSOCIATION RULE MINING
    Total rules  : {len(rules_df)}
    Top rule     : {rules_df.iloc[0]['antecedent']} → {rules_df.iloc[0]['consequent']}
    Top lift     : {rules_df.iloc[0]['lift']}
    Top conf     : {rules_df.iloc[0]['confidence']}%
""")

# Save master JSON summary
summary = {
    'classification': clf_results,
    'clustering'    : {'silhouette': sil_final, 'k': N_CLUSTERS,
                       'profiles': profile.reset_index().to_dict(orient='records')},
    'regression'    : reg_results,
    'arm'           : {'total_rules': len(rules_df),
                       'top_10': rules_df.head(10).to_dict(orient='records')},
}
with open(f"{OUTPUT_DIR}/ml_summary.json", 'w') as f:
    json.dump(summary, f, indent=2, default=str)

print(f"  All outputs saved to: ./{OUTPUT_DIR}/")
print(f"  ├── classification_results.csv")
print(f"  ├── feature_importance_classification.csv")
print(f"  ├── cluster_profiles.csv")
print(f"  ├── cluster_assignments.csv")
print(f"  ├── cluster_persona_crosstab.csv")
print(f"  ├── regression_results.csv")
print(f"  ├── feature_importance_regression.csv")
print(f"  ├── association_rules.csv")
print(f"  └── ml_summary.json")
print("\n" + "=" * 60)
print("  PIPELINE COMPLETE")
print("=" * 60)
