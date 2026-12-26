import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def load_and_preprocess_data():
    # Read the features file in its natural file order
    df = pd.read_csv('outputs/subscriber_features.csv')

    # Fill empty ticket counts with 0 as required
    df['tickets_90d'] = df['tickets_90d'].fillna(0)
    df['high_priority_tickets'] = df['high_priority_tickets'].fillna(0)

    # Define candidates and target
    candidates = [
        'tenure_months', 'monthly_charges_inr', 'support_calls_30d', 'autopay',
        'tickets_90d', 'avg_resolution_hours', 'high_priority_tickets',
        'usage_change_pct', 'usage_3m_avg_gb', 'line', 'contract'
    ]
    y = df['churned'].astype(int)

    # Encode categorical variables
    X = pd.get_dummies(df[candidates], columns=['line', 'contract'], drop_first=True).astype(float)

    # Stratified train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    return X_train, X_test, y_train, y_test

if __name__ == '__main__':
    X_train, X_test, y_train, y_test = load_and_preprocess_data()
    print(f"Data loaded successfully! Train shape: {X_train.shape}, Test shape: {X_test.shape}")

import json
import os
import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Load the features file in its natural file order
df = pd.read_csv('outputs/subscriber_features.csv')

# Fill empty ticket counts with 0 as required
df['tickets_90d'] = df['tickets_90d'].fillna(0)
df['high_priority_tickets'] = df['high_priority_tickets'].fillna(0)

# Define target
y = df['churned'].astype(int)

# Split into stratified 80% train and 20% test partition
# Since features don't affect target distribution or baseline split metrics, we split y
y_train, y_test = train_test_split(
    y, test_size=0.2, random_state=42, stratify=y
)

train_rows = len(y_train)
test_rows = len(y_test)
train_churners = int((y_train == 1).sum())
test_churners = int((y_test == 1).sum())

# Lazy model predicts 0 (does not churn) for everyone on the test partition
# Accuracy = Correct Predictions / Total Predictions
lazy_accuracy = (y_test == 0).sum() / test_rows
# Recall = True Positives / (True Positives + False Negatives)
lazy_recall = 0.0

split_and_baseline_results = {
    'train_rows': int(train_rows),
    'test_rows': int(test_rows),
    'train_churners': int(train_churners),
    'test_churners': int(test_churners),
    'lazy_accuracy': round(float(lazy_accuracy), 4),
    'lazy_recall': round(float(lazy_recall), 4)
}

os.makedirs('outputs', exist_ok=True)
with open('outputs/split_and_baseline.json', 'w', encoding='utf-8') as f:
    json.dump(split_and_baseline_results, f, indent=2)

print(json.dumps(split_and_baseline_results, indent=2))

import os
import numpy as np

import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split

# --- 1. Load Data ---
df = pd.read_csv('outputs/subscriber_features.csv')

# Handle missing values as specified
df['tickets_90d'] = df['tickets_90d'].fillna(0)
df['high_priority_tickets'] = df['high_priority_tickets'].fillna(0)

# Fill missing avg_resolution_hours with its median first as required
med_avg_res = df['avg_resolution_hours'].median()
df['avg_resolution_hours'] = df['avg_resolution_hours'].fillna(med_avg_res)

# Define the 11 target columns to scan
numeric_candidates = [
    'tenure_months', 'monthly_charges_inr', 'support_calls_30d',
    'tickets_90d', 'avg_resolution_hours', 'high_priority_tickets',
    'usage_change_pct', 'usage_3m_avg_gb', 'autopay'
]

# Compute indicator for cancellation_reason (is not empty)
df['cancellation_reason_is_not_empty'] = df['cancellation_reason'].apply(
    lambda x: 1.0 if pd.notna(x) and str(x).strip() != '' else 0.0
)

# Prepare features to scan
scan_features = numeric_candidates + ['retention_offer_declined', 'cancellation_reason_is_not_empty']
y = df['churned'].astype(int)

# --- 2. Leakage Scan (direction-free ROC-AUC) ---
scan_results = []
for feat in scan_features:
    x_val = df[feat].values
    # Compute roc-auc score
    auc = roc_auc_score(y, x_val)
    direction_free_auc = max(auc, 1.0 - auc)
    flagged = direction_free_auc >= 0.90
    # Map name back for writing output
    out_name = 'cancellation_reason' if feat == 'cancellation_reason_is_not_empty' else feat
    scan_results.append({
        'feature': out_name,
        'single_feature_auc': round(direction_free_auc, 4),
        'flagged': str(flagged).lower()
    })

df_scan = pd.DataFrame(scan_results)
os.makedirs('outputs', exist_ok=True)
df_scan.to_csv('outputs/leakage_scan.csv', index=False)
print("--- Leakage Scan ---")
display(df_scan)

# --- 3. Model Comparison ---
# Candidate clean features
clean_features_list = [
    'tenure_months', 'monthly_charges_inr', 'support_calls_30d',
    'tickets_90d', 'avg_resolution_hours', 'high_priority_tickets',
    'usage_change_pct', 'usage_3m_avg_gb', 'autopay'
]

# Dummy-encode line and contract
# Ensure reproducibility by splitting exactly the same way using random_state=42
X_encoded = pd.get_dummies(df[clean_features_list + ['line', 'contract']], columns=['line', 'contract'], drop_first=True).astype(float)

X_clean_train, X_clean_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42, stratify=y
)

# Model 1: Clean Features
pipe_clean = make_pipeline(SimpleImputer(strategy="median"),StandardScaler(), LogisticRegression(random_state=42))
pipe_clean.fit(X_clean_train, y_train)
y_clean_pred_prob = pipe_clean.predict_proba(X_clean_test)[:, 1]
clean_test_auc = roc_auc_score(y_test, y_clean_pred_prob)

# Coefficients analysis for Clean
clean_coefs = np.abs(pipe_clean.named_steps['logisticregression'].coef_[0])
clean_largest = np.max(clean_coefs)
clean_median_others = np.median(np.sort(clean_coefs)[:-1]) # from first to 2nd last element

# Model 2: With Leaks
X_leaks_encoded = X_encoded.copy()
X_leaks_encoded['retention_offer_declined'] = df['retention_offer_declined'].values
X_leaks_encoded['cancellation_reason_is_not_empty'] = df['cancellation_reason_is_not_empty'].values

X_leak_train, X_leak_test, _, _ = train_test_split(
    X_leaks_encoded, y, test_size=0.2, random_state=42, stratify=y
)

pipe_leak = make_pipeline(SimpleImputer(strategy="median"),StandardScaler(), LogisticRegression(random_state=42))
pipe_leak.fit(X_leak_train, y_train)
y_leak_pred_prob = pipe_leak.predict_proba(X_leak_test)[:, 1]
leak_test_auc = roc_auc_score(y_test, y_leak_pred_prob)

# Coefficients analysis for With Leaks
leak_coefs = np.abs(pipe_leak.named_steps['logisticregression'].coef_[0])
leak_largest = np.max(leak_coefs)
leak_median_others = np.median(np.sort(leak_coefs)[:-1])

# Save comparison log
comparison_results = [
    {
        'variant': 'clean',
        'test_auc': round(clean_test_auc, 4),
        'largest_abs_coefficient': round(clean_largest, 4),
        'median_abs_other_coefficients': round(clean_median_others, 4)
    },
    {
        'variant': 'with_leaks',
        'test_auc': round(leak_test_auc, 4),
        'largest_abs_coefficient': round(leak_largest, 4),
        'median_abs_other_coefficients': round(leak_median_others, 4)
    }
]

df_comp = pd.DataFrame(comparison_results)
df_comp.to_csv('outputs/leakage_model_comparison.csv', index=False)
print("\n--- Model Comparison ---")
display(df_comp)

import os
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Classifier imports
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

# 1. Load and prepare feature dataset
df = pd.read_csv('outputs/subscriber_features.csv')

# Handle missing values as specified
df['tickets_90d'] = df['tickets_90d'].fillna(0)
df['high_priority_tickets'] = df['high_priority_tickets'].fillna(0)
df['avg_resolution_hours'] = df['avg_resolution_hours'].fillna(df['avg_resolution_hours'].median())

y = df['churned'].astype(int)

# Independent features for the clean model pipeline
clean_features = [
    'tenure_months', 'monthly_charges_inr', 'support_calls_30d',
    'tickets_90d', 'avg_resolution_hours', 'high_priority_tickets',
    'usage_change_pct', 'usage_3m_avg_gb', 'autopay', 'line', 'contract'
]

X_raw = df[clean_features]

# Standard train/test split matching previous steps exactly
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_raw, y, test_size=0.2, random_state=42, stratify=y
)

# We must convert categorical 'line' and 'contract' using dummy encoding
# To avoid data leakage, we perform get_dummies on the training set raw first,
# or we can do it on X_raw as long as it does not leak any label information.
# Let's perform get_dummies on X_raw first for clean alignment with previous cells.
X_encoded = pd.get_dummies(X_raw, columns=['line', 'contract'], drop_first=True).astype(float)

X_train, X_test, _, _ = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Define the 16 models to evaluate
models_dict = {
    'lr': LogisticRegression(random_state=42, max_iter=1000),
    'knn_k3': KNeighborsClassifier(n_neighbors=3, metric='euclidean'),
    'knn_k5': KNeighborsClassifier(n_neighbors=5, metric='euclidean'),
    'knn_k7': KNeighborsClassifier(n_neighbors=7, metric='euclidean'),
    'knn_k9': KNeighborsClassifier(n_neighbors=9, metric='euclidean'),
    'knn_k11': KNeighborsClassifier(n_neighbors=11, metric='euclidean'),
    'knn_k7_manhattan': KNeighborsClassifier(n_neighbors=7, metric='manhattan', p=1),
    'dt_entropy': DecisionTreeClassifier(criterion='entropy', random_state=42),
    'dt_gini': DecisionTreeClassifier(criterion='gini', random_state=42),
    'dt_entropy_d4': DecisionTreeClassifier(criterion='entropy', max_depth=4, random_state=42),
    'rf_10': RandomForestClassifier(n_estimators=10, random_state=42),
    'rf_20': RandomForestClassifier(n_estimators=20, random_state=42),
    'rf_50': RandomForestClassifier(n_estimators=50, random_state=42),
    'rf_100': RandomForestClassifier(n_estimators=100, random_state=42),
    'gb_lr0.1': GradientBoostingClassifier(learning_rate=0.1, max_depth=3, n_estimators=100, random_state=42),
    'gb_lr0.5': GradientBoostingClassifier(learning_rate=0.5, max_depth=3, n_estimators=100, random_state=42)
}

# Define numeric columns for scaling
# Standardize all columns of X_train (since get_dummies outputs are 1.0/0.0 floats)
# Scaling binary features preserves their relationships and works best with pipeline uniformity.

scoring = ['f1', 'roc_auc', 'accuracy']
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

comparison_rows = []

for name, clf in models_dict.items():
    pipeline = Pipeline([("imputer", SimpleImputer(strategy="median")),
        ('scaler', StandardScaler()),
        ('classifier', clf)
    ])

    # Track fit times manually to capture fit time average precisely
    t0 = time.perf_counter()
    cv_results = cross_validate(
        pipeline, X_train, y_train, cv=cv, scoring=scoring, return_train_score=True
    )
    fit_time = cv_results['fit_time'].mean()

    cv_f1_mean = cv_results['test_f1'].mean()
    cv_f1_std = cv_results['test_f1'].std(ddof=1) if len(cv_results['test_f1']) > 1 else 0.0

    cv_auc_mean = cv_results['test_roc_auc'].mean()
    cv_auc_std = cv_results['test_roc_auc'].std(ddof=1) if len(cv_results['test_roc_auc']) > 1 else 0.0

    cv_accuracy_mean = cv_results['test_accuracy'].mean()
    train_accuracy_mean = cv_results['train_accuracy'].mean()

    cv_auc_low = cv_auc_mean - 2 * cv_auc_std
    cv_auc_high = cv_auc_mean + 2 * cv_auc_std

    comparison_rows.append({
        'model': name,
        'cv_f1_mean': round(cv_f1_mean, 4),
        'cv_f1_std': round(cv_f1_std, 4),
        'cv_auc_mean': round(cv_auc_mean, 4),
        'cv_auc_std': round(cv_auc_std, 4),
        'cv_auc_low': round(cv_auc_low, 4),
        'cv_auc_high': round(cv_auc_high, 4),
        'cv_accuracy_mean': round(cv_accuracy_mean, 4),
        'train_accuracy_mean': round(train_accuracy_mean, 4),
        'fit_seconds_mean': round(fit_time, 4)
    })

df_comparison = pd.DataFrame(comparison_rows)
os.makedirs('outputs', exist_ok=True)
df_comparison.to_csv('outputs/model_comparison.csv', index=False)
print("--- Model Comparison Complete ---")
display(df_comparison)

import os
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from imblearn.over_sampling import SMOTE

# 1. Load the features file in its natural file order
df = pd.read_csv('outputs/subscriber_features.csv')

# Fill empty ticket counts with 0 as required
df['tickets_90d'] = df['tickets_90d'].fillna(0)
df['high_priority_tickets'] = df['high_priority_tickets'].fillna(0)
med_avg_res = df['avg_resolution_hours'].median()
df['avg_resolution_hours'] = df['avg_resolution_hours'].fillna(med_avg_res)

# Define target and predictors
clean_features = [
    'tenure_months', 'monthly_charges_inr', 'support_calls_30d',
    'tickets_90d', 'avg_resolution_hours', 'high_priority_tickets',
    'usage_change_pct', 'usage_3m_avg_gb', 'autopay', 'line', 'contract'
]
y = df['churned'].astype(int)
X_raw = df[clean_features]

# Categorical dummy-encoding matching previous steps
X_encoded = pd.get_dummies(X_raw, columns=['line', 'contract'], drop_first=True).astype(float)

# Stratified train/test split (80-20)
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42, stratify=y
)

# Fit standardizer scaler on train partition only
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_raw)
X_test_scaled = scaler.transform(X_test_raw)

# Scored strategy list
imbalance_results = []

# --- Strategy (a): No Correction ---
clf_none = LogisticRegression(random_state=42, max_iter=1000)
clf_none.fit(X_train_scaled, y_train)
y_pred_none = clf_none.predict(X_test_scaled)
y_prob_none = clf_none.predict_proba(X_test_scaled)[:, 1]

imbalance_results.append({
    'strategy': 'none',
    'accuracy': round(accuracy_score(y_test, y_pred_none), 4),
    'precision': round(precision_score(y_test, y_pred_none, zero_division=0), 4),
    'recall': round(recall_score(y_test, y_pred_none, zero_division=0), 4),
    'f1': round(f1_score(y_test, y_pred_none, zero_division=0), 4),
    'roc_auc': round(roc_auc_score(y_test, y_prob_none), 4)
})

# --- Strategy (b): class_weight="balanced" ---
clf_balanced = LogisticRegression(random_state=42, class_weight='balanced', max_iter=1000)
clf_balanced.fit(X_train_scaled, y_train)
y_pred_balanced = clf_balanced.predict(X_test_scaled)
y_prob_balanced = clf_balanced.predict_proba(X_test_scaled)[:, 1]

imbalance_results.append({
    'strategy': 'class_weight_balanced',
    'accuracy': round(accuracy_score(y_test, y_pred_balanced), 4),
    'precision': round(precision_score(y_test, y_pred_balanced, zero_division=0), 4),
    'recall': round(recall_score(y_test, y_pred_balanced, zero_division=0), 4),
    'f1': round(f1_score(y_test, y_pred_balanced, zero_division=0), 4),
    'roc_auc': round(roc_auc_score(y_test, y_prob_balanced), 4)
})

# --- Strategy (c): SMOTE over-sampling applied to scaled training rows only ---
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)

clf_smote = LogisticRegression(random_state=42, max_iter=1000)
clf_smote.fit(X_train_smote, y_train_smote)
y_pred_smote = clf_smote.predict(X_test_scaled)
y_prob_smote = clf_smote.predict_proba(X_test_scaled)[:, 1]

imbalance_results.append({
    'strategy': 'smote',
    'accuracy': round(accuracy_score(y_test, y_pred_smote), 4),
    'precision': round(precision_score(y_test, y_pred_smote, zero_division=0), 4),
    'recall': round(recall_score(y_test, y_pred_smote, zero_division=0), 4),
    'f1': round(f1_score(y_test, y_pred_smote, zero_division=0), 4),
    'roc_auc': round(roc_auc_score(y_test, y_prob_smote), 4)
})

# Write results comparison
df_imbalance = pd.DataFrame(imbalance_results)
os.makedirs('outputs', exist_ok=True)
df_imbalance.to_csv('outputs/imbalance_comparison.csv', index=False)
print("--- outputs/imbalance_comparison.csv ---")
display(df_imbalance)

# Update split_and_baseline.json
json_path = 'outputs/split_and_baseline.json'
if os.path.exists(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        baseline_data = json.load(f)
else:
    baseline_data = {}

baseline_data['smote_train_rows'] = int(X_train_smote.shape[0])
baseline_data['smote_train_churners'] = int((y_train_smote == 1).sum())

with open(json_path, 'w', encoding='utf-8') as f:
    json.dump(baseline_data, f, indent=2)

print("\n--- Updated outputs/split_and_baseline.json ---")
print(json.dumps(baseline_data, indent=2))

import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# 1. Load the features file
df = pd.read_csv('outputs/subscriber_features.csv')

# Handle missing values as specified
df['tickets_90d'] = df['tickets_90d'].fillna(0)
df['high_priority_tickets'] = df['high_priority_tickets'].fillna(0)
df['avg_resolution_hours'] = df['avg_resolution_hours'].fillna(df['avg_resolution_hours'].median())

y = df['churned'].astype(int)
clean_features = [
    'tenure_months', 'monthly_charges_inr', 'support_calls_30d',
    'tickets_90d', 'avg_resolution_hours', 'high_priority_tickets',
    'usage_change_pct', 'usage_3m_avg_gb', 'autopay', 'line', 'contract'
]
X_raw = df[clean_features]

# Categorical dummy-encoding matching previous steps
X_encoded = pd.get_dummies(X_raw, columns=['line', 'contract'], drop_first=True).astype(float)

# Stratified train/test split (80-20)
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42, stratify=y
)

# Fit standardizer scaler on train partition only
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_raw)
X_test_scaled = scaler.transform(X_test_raw)

# Fit standard plain Logistic Regression (no class weighting)
clf = LogisticRegression(random_state=42, max_iter=1000)
clf.fit(X_train_scaled, y_train)

# Predict probabilities for the test partition
y_prob = clf.predict_proba(X_test_scaled)[:, 1]

# Scan thresholds from 0.10 to 0.70 inclusive
thresholds = np.arange(0.10, 0.71, 0.05)
table_rows = []

for t in thresholds:
    # Contacted if probability >= t
    y_pred_t = (y_prob >= t).astype(int)

    # Calculate confusion matrix components manually
    tp = int(((y_pred_t == 1) & (y_test == 1)).sum())
    fp = int(((y_pred_t == 1) & (y_test == 0)).sum())
    fn = int(((y_pred_t == 0) & (y_test == 1)).sum())

    # Metrics calculations
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    # Net financial value metric
    net_value = tp * 0.35 * 4800 - (tp + fp) * 500

    table_rows.append({
        'threshold': round(float(t), 2),
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'precision': round(precision, 4),
        'recall': round(recall, 4),
        'f1': round(f1, 4),
        'net_value_inr': float(net_value)
    })

df_table = pd.DataFrame(table_rows)
os.makedirs('outputs', exist_ok=True)
df_table.to_csv('outputs/threshold_table.csv', index=False)
print("--- outputs/threshold_table.csv ---")
display(df_table)

# Identify optimal elements (net-value and F1 maximums with tie-breaker logic)
max_net_val = df_table['net_value_inr'].max()
optimal_row = df_table[df_table['net_value_inr'] == max_net_val].iloc[0]

max_f1_val = df_table['f1'].max()
# On tie, choose the lower threshold (iloc[0] because sorted ascending by threshold)
f1_optimal_row = df_table[df_table['f1'] == max_f1_val].iloc[0]

chosen_threshold_summary = {
    'threshold': float(optimal_row['threshold']),
    'net_value_inr': float(optimal_row['net_value_inr']),
    'f1_optimal_threshold': float(f1_optimal_row['threshold']),
    'net_value_at_f1_optimal_inr': float(f1_optimal_row['net_value_inr'])
}

with open('outputs/chosen_threshold.json', 'w', encoding='utf-8') as f:
    json.dump(chosen_threshold_summary, f, indent=2)

print("\n--- outputs/chosen_threshold.json ---")
print(json.dumps(chosen_threshold_summary, indent=2))

import os
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

def main():
    # 1. Load data
    df = pd.read_csv('outputs/subscriber_features.csv')
    df['tickets_90d'] = df['tickets_90d'].fillna(0)
    df['high_priority_tickets'] = df['high_priority_tickets'].fillna(0)
    df['avg_resolution_hours'] = df['avg_resolution_hours'].fillna(df['avg_resolution_hours'].median())

    y = df['churned'].astype(int)
    clean_features = [
        'tenure_months', 'monthly_charges_inr', 'support_calls_30d',
        'tickets_90d', 'avg_resolution_hours', 'high_priority_tickets',
        'usage_change_pct', 'usage_3m_avg_gb', 'autopay', 'line', 'contract'
    ]
    X_raw = df[clean_features]
    X_encoded = pd.get_dummies(X_raw, columns=['line', 'contract'], drop_first=True).astype(float)

    # Split matching random_state 42 to get the exact training rows used for coefficients
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y, test_size=0.2, random_state=42, stratify=y
    )

    # Fit Logistic Regression on standardized training features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    clf = LogisticRegression(random_state=42, max_iter=1000)
    clf.fit(X_train_scaled, y_train)

    # Write coefficients to CSV
    coef_df = pd.DataFrame({
        'feature': X_encoded.columns,
        'coefficient': np.round(clf.coef_[0], 4)
    })
    os.makedirs('outputs', exist_ok=True)
    coef_df.to_csv('outputs/lr_coefficients.csv', index=False)
    print("--- Written outputs/lr_coefficients.csv ---")
    display(coef_df)

    # 2. Score everyone out-of-fold using cross_val_predict on the full dataset
    pipeline = make_pipeline(StandardScaler(), LogisticRegression(random_state=42, max_iter=1000))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Out-of-fold probabilities
    oof_probs = cross_val_predict(pipeline, X_encoded, y, cv=cv, method='predict_proba')[:, 1]
    oof_auc = roc_auc_score(y, oof_probs)

    # Define Risk Bands based on T = 0.30
    T = 0.30

    risk_bands = []
    for p in oof_probs:
        if p >= T:
            risk_bands.append('High')
        elif p >= (T / 2.0):
            risk_bands.append('Medium')
        else:
            risk_bands.append('Low')

    scores_df = pd.DataFrame({
        'subscriber_id': df['subscriber_id'],
        'churn_probability': np.round(oof_probs, 4),
        'risk_band': risk_bands
    })
    scores_df.to_csv('outputs/churn_scores.csv', index=False)
    print("\n--- Written outputs/churn_scores.csv ---")
    display(scores_df.head())

    # 3. Compute Summary Statistics
    scores_df['actual_churn'] = y.values

    rows_per_band = scores_df['risk_band'].value_counts().to_dict()

    churn_rate_per_band = {}
    for band in ['High', 'Medium', 'Low']:
        band_subset = scores_df[scores_df['risk_band'] == band]
        if len(band_subset) > 0:
            churn_rate_per_band[band] = round(float(band_subset['actual_churn'].mean()), 4)
        else:
            churn_rate_per_band[band] = 0.0

    # Re-order dict to ensure stable key order
    rows_per_band = {b: int(rows_per_band.get(b, 0)) for b in ['High', 'Medium', 'Low']}

    summary = {
        'oof_roc_auc': round(float(oof_auc), 4),
        'threshold': T,
        'rows_per_band': rows_per_band,
        'churn_rate_per_band': churn_rate_per_band
    }

    with open('outputs/churn_scores_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)

    print("\n--- Written outputs/churn_scores_summary.json ---")
    print(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()

