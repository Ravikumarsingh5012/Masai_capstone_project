import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import os
from charts import chart_city_bar, chart_resolution_hist, chart_corr_heatmap

def test_city_bar_title_has_a_digit():
    df_tickets = pd.read_csv("data/clean/tickets.csv")
    fig = chart_city_bar(df_tickets)
    ax = fig.axes[0]

    # Title contains at least one digit
    assert any(ch.isdigit() for ch in ax.get_title()), "Title must contain a digit!"

    # Y-axis starts at 0
    assert ax.get_ylim()[0] == 0, "Y-axis must start at 0!"

    # Has no legend
    assert ax.get_legend() is None, "Bar chart must not have a legend!"

    plt.close(fig)

def test_resolution_hist_title_has_a_digit_and_many_bars():
    df_tickets = pd.read_csv("data/clean/tickets.csv")
    fig = chart_resolution_hist(df_tickets)
    ax = fig.axes[0]

    # Title contains at least one digit
    assert any(ch.isdigit() for ch in ax.get_title()), "Title must contain a digit!"

    # Histogram has more than 5 bars
    assert len(ax.patches) > 5, "Histogram must contain more than 5 bars!"

    plt.close(fig)

def test_corr_heatmap_title_has_a_digit():
    df_feat = pd.read_csv("outputs/subscriber_features.csv")
    fig = chart_corr_heatmap(df_feat)
    ax = fig.axes[0]

    # Title contains at least one digit
    assert any(ch.isdigit() for ch in ax.get_title()), "Title must contain a digit!"

    plt.close(fig)
