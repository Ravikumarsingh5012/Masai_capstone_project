import os
import random
import pandas as pd
import numpy as np

def main():
    # Load raw and cleaned subscribers to trace non-missing and valid charges
    df_raw = pd.read_csv('data/raw_subscribers.csv', dtype=str, keep_default_na=False)
    df_clean = pd.read_csv('data/clean/subscribers.csv')

    # To check which raw monthly charges were missing or invalid
    # Missing values are empty, NA, null, None
    null_placeholders = {'', 'NA', 'null', 'None'}

    # Mark raw rows with missing or invalid charges
    def is_invalid_charge(val):
        val_str = str(val).strip()
        if val_str in null_placeholders:
            return True
        try:
            f = float(val_str)
            return f <= 0
        except ValueError:
            return True

    raw_invalid_ids = set(
        df_raw[df_raw['monthly_charges_inr'].apply(is_invalid_charge)]['subscriber_id']
    )

    # Select clean subscribers whose monthly_charges_inr was valid in the raw file
    df_exp = df_clean[~df_clean['subscriber_id'].isin(raw_invalid_ids)].copy()
    # Ensure sorting by subscriber_id order
    df_exp = df_exp.sort_values(by='subscriber_id').reset_index(drop=True)

    n = len(df_exp)
    rng = random.Random(7)
    hidden_indices = rng.sample(range(n), 200)

    # Split into hidden rows (test set) and remaining rows (train set)
    df_train = df_exp.drop(index=hidden_indices).copy()
    df_test = df_exp.iloc[hidden_indices].copy()

    actual_charges = df_test['monthly_charges_inr'].values

    # Compute imputation values on the remaining (train) rows
    global_mean = df_train['monthly_charges_inr'].mean()
    global_median = df_train['monthly_charges_inr'].median()
    plan_medians = df_train.groupby('plan_id')['monthly_charges_inr'].median().to_dict()

    # Impute and calculate MAE
    mae_mean = np.mean(np.abs(actual_charges - global_mean))
    mae_median = np.mean(np.abs(actual_charges - global_median))

    # Plan-level median fallback to global median if plan not present in train
    test_plan_medians = df_test['plan_id'].map(plan_medians).fillna(global_median).values
    mae_plan_median = np.mean(np.abs(actual_charges - test_plan_medians))

    # Write results
    results = [
        {'strategy': 'global_mean', 'mae_inr': round(mae_mean,2)},
        {'strategy': 'global_median', 'mae_inr': round(mae_median,2)},
        {'strategy': 'plan_median', 'mae_inr': round(mae_plan_median,2)}
    ]

    df_res = pd.DataFrame(results)
    os.makedirs('outputs', exist_ok=True)
    df_res.to_csv('outputs/imputation_experiment.csv', index=False)

    print(df_res.to_string(index=False))

if __name__ == '__main__':
    main()
