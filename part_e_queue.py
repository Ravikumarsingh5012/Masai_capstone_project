import os
import json
import pandas as pd
import numpy as np

def main():
    # 1. Load the inputs
    df_extractions = pd.read_csv('outputs/extraction_results.csv')
    df_tickets = pd.read_csv('data/clean/tickets.csv')
    df_scores = pd.read_csv('outputs/churn_scores.csv')
    df_features = pd.read_csv('outputs/subscriber_features.csv')

    # Filter to success cases only (the 293 accepted extractions)
    df_success = df_extractions[df_extractions['status'] == 'success'].copy()

    # Merge ticket details
    df_merged = df_success.merge(df_tickets[['ticket_id', 'subscriber_id', 'created_at']], on='ticket_id', how='inner')

    # Merge subscriber scores
    df_merged = df_merged.merge(df_scores[['subscriber_id', 'churn_probability', 'risk_band']], on='subscriber_id', how='inner')

    # 2. Build sorting keys mappings
    urgency_map = {'urgent': 1, 'normal': 2, 'low': 3}
    risk_map = {'High': 1, 'Medium': 2, 'Low': 3}

    df_merged['urgency_rank'] = df_merged['urgency'].map(urgency_map)
    df_merged['risk_rank'] = df_merged['risk_band'].map(risk_map)

    # Sort & pick top 25 for Urgency-Only Queue
    df_urgency_only = df_merged.sort_values(
        by=['urgency_rank', 'created_at', 'ticket_id'],
        ascending=[True, True, True]
    ).head(25).copy()

    # Sort & pick top 25 for Risk-Aware Queue
    df_risk_aware = df_merged.sort_values(
        by=['urgency_rank', 'risk_rank', 'created_at', 'ticket_id'],
        ascending=[True, True, True, True]
    ).head(25).copy()

    # Export Risk-Aware Queue
    risk_aware_cols = ['ticket_id', 'subscriber_id', 'urgency', 'issue_type', 'risk_band', 'churn_probability']
    os.makedirs('outputs', exist_ok=True)
    df_risk_aware[risk_aware_cols].to_csv('outputs/priority_queue.csv', index=False)
    print("Successfully wrote outputs/priority_queue.csv")

    # 3. Calculate metrics for outputs/queue_evaluation.json
    base_churn_rate = float(df_features['churned'].mean())

    def get_queue_metrics(df_queue):
        unique_subs = df_queue['subscriber_id'].unique()
        subset_features = df_features[df_features['subscriber_id'].isin(unique_subs)]
        actual_churners = int(subset_features['churned'].sum())
        churn_rate = float(subset_features['churned'].mean()) if len(subset_features) > 0 else 0.0
        return len(unique_subs), churn_rate

    urgency_subs_count, urgency_churn_rate = get_queue_metrics(df_urgency_only)
    risk_subs_count, risk_churn_rate = get_queue_metrics(df_risk_aware)

    risk_aware_lift = risk_churn_rate / base_churn_rate if base_churn_rate > 0 else 0.0
    urgency_only_low_band_tickets = int((df_urgency_only['risk_band'] == 'Low').sum())

    evaluation = {
        "base_churn_rate": round(base_churn_rate, 4),
        "urgency_only_distinct_subscribers": urgency_subs_count,
        "urgency_only_churn_rate": round(urgency_churn_rate, 4),
        "risk_aware_distinct_subscribers": risk_subs_count,
        "risk_aware_churn_rate": round(risk_churn_rate, 4),
        "risk_aware_lift": round(risk_aware_lift, 4),
        "urgency_only_low_band_tickets": urgency_only_low_band_tickets
    }

    with open('outputs/queue_evaluation.json', 'w', encoding='utf-8') as f:
        json.dump(evaluation, f, indent=2)
    print("Successfully wrote outputs/queue_evaluation.json:")
    print(json.dumps(evaluation, indent=2))

if __name__ == '__main__':
    main()
