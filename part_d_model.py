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
