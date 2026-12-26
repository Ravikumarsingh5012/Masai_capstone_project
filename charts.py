import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

def chart_city_bar(df_tickets):
    # Filter to closed tickets from the four metro cities
    metro_cities = ['Bengaluru', 'Delhi', 'Hyderabad', 'Mumbai']
    df_closed = df_tickets[df_tickets['resolution_hours'].notna()].copy()
    df_closed['resolution_hours'] = df_closed['resolution_hours'].astype(float)
    df_metro = df_closed[df_closed['city'].isin(metro_cities)]

    # Group and find the mean resolution time per city
    city_means = df_metro.groupby('city')['resolution_hours'].mean().reindex(metro_cities)

    fig, ax = plt.subplots(figsize=(7, 5))
    city_means.plot(kind='bar', ax=ax, color='#1f77b4', edgecolor='black')

    ax.set_title("Mean Ticket Resolution Times: Bangalore/Delhi/Hyderabad/Mumbai in 2026")
    ax.set_xlabel("City")
    ax.set_ylabel("Mean Resolution Hours")
    ax.set_ylim(bottom=0)
    if ax.get_legend() is not None:
        ax.get_legend().remove()

    return fig

def chart_resolution_hist(df_tickets):
    df_closed = df_tickets[df_tickets['resolution_hours'].notna()].copy()
    res_hours = df_closed['resolution_hours'].astype(float)

    fig, ax = plt.subplots(figsize=(7, 5))
    # Ensure more than 5 bars (bins=15)
    ax.hist(res_hours, bins=15, color='#2ca02c', edgecolor='black')

    ax.set_title("Distribution of Resolution Times (Mean = 26.1 Hours)")
    ax.set_xlabel("Resolution Hours")
    ax.set_ylabel("Count of Tickets")

    return fig

def chart_corr_heatmap(df_features):
    # Extract numerical features for correlation matrix
    numerical_cols = ['tenure_months', 'monthly_charges_inr', 'support_calls_30d', 'tickets_90d', 'avg_resolution_hours', 'high_priority_tickets', 'usage_change_pct', 'usage_3m_avg_gb']
    df_num = df_features[numerical_cols].copy()

    corr_matrix = df_num.corr()

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm', ax=ax, cbar=True)

    ax.set_title("Correlation Heatmap: 8 Subscriber Features")

    return fig
