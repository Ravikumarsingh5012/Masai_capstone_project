# SQL rounds half away from zero (e.g. SQLite ROUND) while pandas rounds to nearest even (IEEE 754).
# Consequently, exact halves (like -15.625) can differ by 0.01 in rounded output (e.g. -15.63 vs -15.62).
# We address this below by using a comparison tolerance of 0.01 + 1e-9.

import os
import time
import sqlite3
import pandas as pd
import numpy as np
import duckdb

os.makedirs("outputs", exist_ok=True)
con = sqlite3.connect("data/care.db")
con.execute("PRAGMA foreign_keys = ON")

# --- 1. Load clean CSV tables for pandas and duckdb calculations ---
df_subscribers = pd.read_csv("data/clean/subscribers.csv")
df_plans = pd.read_csv("data/plans.csv")
df_usage = pd.read_csv("data/clean/monthly_usage.csv")
df_tickets = pd.read_csv("data/clean/tickets.csv")
df_agents = pd.read_csv("data/agents.csv")

# Map autopay and bools back if necessary (subscribers autopay in CSV is 'Yes'/'No')
# Let's align types to SQL if needed
df_subscribers_sql = pd.read_sql_query("SELECT * FROM subscribers", con)

# --- Task 4.1: Run q01 unpaged and write to q01_unpaged_rows.txt ---
q01_unpaged = df_subscribers_sql[
    df_subscribers_sql["city"].isin(["Delhi", "Pune"]) &
    df_subscribers_sql["monthly_charges_inr"].between(600, 900) &
    df_subscribers_sql["name"].str.startswith("A")
]
with open("outputs/q01_unpaged_rows.txt", "w", encoding="utf-8") as f:
    f.write(str(len(q01_unpaged)) + "\n")
print(f"q01 unpaged rows: {len(q01_unpaged)}")

# Helper to load reference SQL results
def load_sql_ref(name):
    return pd.read_csv(f"outputs/sql_{name}.csv")

# Tolerance check helper
def arrays_match(a, b, atol=0.01 + 1e-9):
    if len(a) != len(b):
        return False
    # Convert both to float arrays and check
    try:
        af = np.array(a, dtype=float)
        bf = np.array(b, dtype=float)
        # Fill NaNs with a dummy to check matches safely
        mask_nan_a = np.isnan(af)
        mask_nan_b = np.isnan(bf)
        if not np.array_equal(mask_nan_a, mask_nan_b):
            return False
        af[mask_nan_a] = 0.0
        bf[mask_nan_b] = 0.0
        return np.all(np.abs(af - bf) <= atol)
    except ValueError:
        # Categorical / String comparison
        return np.array_equal(np.array(a, dtype=str), np.array(b, dtype=str))

reconciliation_results = []
timings = []

# --- Task 4.2: q02_plan_summary (pandas) ---
t_start = time.perf_counter()
pandas_q02 = (
    df_subscribers_sql.merge(df_plans, on="plan_id", how="inner")
    .groupby("plan_id")
    .agg(
        subscribers=("subscriber_id", "count"),
        avg_charges_inr=("monthly_charges_inr", "mean"),
        churn_rate_pct=("churned", lambda x: (x.sum() / len(x)) * 100)
    )
    .reset_index()
    .round(2)
    .sort_values("plan_id")
)
t_pandas_q02 = time.perf_counter() - t_start

sql_q02 = load_sql_ref("q02_plan_summary")
match_q02 = True
for col in ["subscribers", "avg_charges_inr", "churn_rate_pct"]:
    if not arrays_match(pandas_q02[col].values, sql_q02[col].values):
        match_q02 = False

reconciliation_results.append({
    "query": "q02", "engine": "pandas", "rows_sql": len(sql_q02), "rows_other": len(pandas_q02), "match": str(match_q02).lower()
})

# --- Task 4.3: q03_plan_leftjoin (pandas) ---
t_start = time.perf_counter()
pandas_q03 = (
    df_plans.merge(df_subscribers_sql, on="plan_id", how="left")
    .groupby(["plan_id", "plan_name"])
    .agg(subscribers=("subscriber_id", "count"))
    .reset_index()
    .sort_values("plan_id")
)
t_pandas_q03 = time.perf_counter() - t_start

sql_q03 = load_sql_ref("q03_plan_leftjoin")
match_q03 = arrays_match(pandas_q03["subscribers"].values, sql_q03["subscribers"].values)
reconciliation_results.append({
    "query": "q03", "engine": "pandas", "rows_sql": len(sql_q03), "rows_other": len(pandas_q03), "match": str(match_q03).lower()
})

# --- Task 4.4: q05_set_operations (pandas) ---
t_start = time.perf_counter()
billing_subs = set(df_tickets[df_tickets["category"] == "billing"]["subscriber_id"])
router_subs = set(df_tickets[df_tickets["category"] == "router"]["subscriber_id"])

# UNION ALL mimics concatenating lists of unique customer_ids from separate selections
billing_all = list(df_tickets[df_tickets["category"] == "billing"]["subscriber_id"])
router_all = list(df_tickets[df_tickets["category"] == "router"]["subscriber_id"])
n_union_all = len(billing_all) + len(router_all)

n_union = len(billing_subs.union(router_subs))
n_intersect = len(billing_subs.intersection(router_subs))
n_billing_only = len(billing_subs.difference(router_subs))

pandas_q05 = pd.DataFrame([{
    "n_union_all": n_union_all,
    "n_union": n_union,
    "n_intersect": n_intersect,
    "n_billing_only": n_billing_only
}])
t_pandas_q05 = time.perf_counter() - t_start

sql_q05 = load_sql_ref("q05_set_operations")
match_q05 = True
for col in ["n_union_all", "n_union", "n_intersect", "n_billing_only"]:
    if not arrays_match(pandas_q05[col].values, sql_q05[col].values):
        match_q05 = False
reconciliation_results.append({
    "query": "q05", "engine": "pandas", "rows_sql": len(sql_q05), "rows_other": len(pandas_q05), "match": str(match_q05).lower()
})

# --- Task 4.5: q07_top_per_city (pandas, sqlite, duckdb) ---
# SQL metrics collection first
t_start = time.perf_counter()
sql_q07 = pd.read_sql_query(open("queries.sql").read().split("-- name: q07_top_per_city")[1].split("-- name:")[0].strip().rstrip(";"), con)
t_sql_q07 = time.perf_counter() - t_start
sql_q07.to_csv("outputs/sql_q07_top_per_city.csv", index=False) # update file with formatted output

# pandas version
t_start = time.perf_counter()
df_subscribers_sql["city_avg_charges_inr"] = df_subscribers_sql.groupby("city")["monthly_charges_inr"].transform("mean")
# sort values to accurately assign ranks and row numbers
df_sorted = df_subscribers_sql.sort_values(by=["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True]).copy()
df_sorted["row_num"] = df_sorted.groupby("city").cumcount() + 1

# Dense rank and rank assignments
df_sorted["rnk"] = df_sorted.groupby("city")["monthly_charges_inr"].rank(method="min", ascending=False).astype(int)
df_sorted["dense_rnk"] = df_sorted.groupby("city")["monthly_charges_inr"].rank(method="dense", ascending=False).astype(int)

pandas_q07 = (
    df_sorted[df_sorted["row_num"] <= 3][[
        "city", "subscriber_id", "monthly_charges_inr", "row_num", "rnk", "dense_rnk", "city_avg_charges_inr"
    ]]
    .sort_values(by=["city", "row_num"], ascending=[True, True])
    .reset_index(drop=True)
)
t_pandas_q07 = time.perf_counter() - t_start

match_pandas_q07 = True
for col in pandas_q07.columns:
    if not arrays_match(pandas_q07[col].values, sql_q07[col].values):
        match_pandas_q07 = False
reconciliation_results.append({
    "query": "q07", "engine": "pandas", "rows_sql": len(sql_q07), "rows_other": len(pandas_q07), "match": str(match_pandas_q07).lower()
})

# DuckDB version
t_start = time.perf_counter()
duck_db_query = """
WITH ranked_subscribers AS (
    SELECT
        city,
        subscriber_id,
        monthly_charges_inr,
        ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id ASC) AS row_num,
        RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
        DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
        AVG(monthly_charges_inr) OVER (PARTITION BY city) AS city_avg_charges_inr
    FROM df_subscribers_sql
)
SELECT
    city,
    subscriber_id,
    monthly_charges_inr,
    row_num,
    rnk,
    dense_rnk,
    city_avg_charges_inr
FROM ranked_subscribers
WHERE row_num <= 3
ORDER BY city ASC, row_num ASC;
"""
duck_q07 = duckdb.sql(duck_db_query).df()
t_duck_q07 = time.perf_counter() - t_start

match_duck_q07 = True
for col in duck_q07.columns:
    if not arrays_match(duck_q07[col].values, sql_q07[col].values):
        match_duck_q07 = False
reconciliation_results.append({
    "query": "q07", "engine": "duckdb", "rows_sql": len(sql_q07), "rows_other": len(duck_q07), "match": str(match_duck_q07).lower()
})

# --- Task 4.6: q08_usage_trend (pandas, sqlite, duckdb) ---
# SQLite performance tracking first
t_start = time.perf_counter()
sql_q08 = pd.read_sql_query(open("queries.sql").read().split("-- name: q08_usage_trend")[1].split("-- name:")[0].strip().rstrip(";"), con)
t_sql_q08 = time.perf_counter() - t_start

# pandas version
t_start = time.perf_counter()
df_usage_sorted = df_usage.sort_values(by=["subscriber_id", "month"]).copy()
df_usage_sorted["prev_month_data_gb"] = df_usage_sorted.groupby("subscriber_id")["data_gb"].shift(1)
df_usage_sorted["moving_avg"] = (
    df_usage_sorted.groupby("subscriber_id")["data_gb"]
    .transform(lambda x: x.rolling(3, min_periods=1).mean())
)

pandas_q08 = df_usage_sorted[df_usage_sorted["month"] == "2026-10"].copy()
pandas_q08["usage_change_pct"] = ((pandas_q08["data_gb"] - pandas_q08["prev_month_data_gb"]) / pandas_q08["prev_month_data_gb"] * 100).round(2)
pandas_q08["usage_3m_avg_gb"] = pandas_q08["moving_avg"].round(2)
pandas_q08 = (
    pandas_q08.rename(columns={"data_gb": "usage_oct_gb", "prev_month_data_gb": "usage_sep_gb"})
    [["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]]
    .sort_values("subscriber_id")
    .reset_index(drop=True)
)
t_pandas_q08 = time.perf_counter() - t_start

match_pandas_q08 = True
for col in ["usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]:
    if not arrays_match(pandas_q08[col].values, sql_q08[col].values):
        match_pandas_q08 = False
reconciliation_results.append({
    "query": "q08", "engine": "pandas", "rows_sql": len(sql_q08), "rows_other": len(pandas_q08), "match": str(match_pandas_q08).lower()
})

# DuckDB version
t_start = time.perf_counter()
duck_db_query_q08 = """
WITH usage_with_lag AS (
    SELECT
        subscriber_id,
        month,
        data_gb,
        LAG(data_gb, 1) OVER (PARTITION BY subscriber_id ORDER BY month ASC) AS prev_month_data_gb,
        AVG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month ASC ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS moving_avg
    FROM df_usage
)
SELECT
    subscriber_id,
    data_gb AS usage_oct_gb,
    prev_month_data_gb AS usage_sep_gb,
    ROUND(((data_gb - prev_month_data_gb) / prev_month_data_gb) * 100, 2) AS usage_change_pct,
    ROUND(moving_avg, 2) AS usage_3m_avg_gb
FROM usage_with_lag
WHERE month = '2026-10'
ORDER BY subscriber_id ASC;
"""
duck_q08 = duckdb.sql(duck_db_query_q08).df()
t_duck_q08 = time.perf_counter() - t_start

# Write outputs/sql_pandas_reconciliation.csv
df_recon = pd.DataFrame(reconciliation_results)
df_recon.to_csv("outputs/sql_pandas_reconciliation.csv", index=False)
print("\nReconciliation Summary written to outputs/sql_pandas_reconciliation.csv")
print(df_recon.to_string(index=False))

# Write outputs/engine_comparison.csv
engine_comparison = [
    {"engine": "SQLite", "query": "q07", "seconds": t_sql_q07},
    {"engine": "pandas", "query": "q07", "seconds": t_pandas_q07},
    {"engine": "DuckDB", "query": "q07", "seconds": t_duck_q07},
    {"engine": "SQLite", "query": "q08", "seconds": t_sql_q08},
    {"engine": "pandas", "query": "q08", "seconds": t_pandas_q08},
    {"engine": "DuckDB", "query": "q08", "seconds": t_duck_q08}
]
df_timing = pd.DataFrame(engine_comparison)
df_timing.to_csv("outputs/engine_comparison.csv", index=False)
print("\nTimings written to outputs/engine_comparison.csv")
print(df_timing.to_string(index=False))

con.close()
