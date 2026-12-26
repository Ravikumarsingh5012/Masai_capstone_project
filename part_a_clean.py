import os
import json
import hashlib
import pandas as pd
import numpy as np
from schema_check import SCHEMA, validate_record

def run_pipeline():
    # Read original raw files
    df_subs_raw = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    df_plans = pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)
    valid_plans = set(df_plans["plan_id"].unique())
    
    # Read JSON tickets
    with open("data/ticket_store.json", "r", encoding="utf-8") as f:
        tickets_raw = json.load(f)
    df_tickets_raw = pd.DataFrame(tickets_raw)
    
    # Read usage
    df_usage_raw = pd.read_csv("data/monthly_usage.csv", dtype=str, keep_default_na=False)
    
    rejected_rows = []
    stats = {}
    
    # Step 1. Trim columns and collapse repeated inner spaces
    df_subs = df_subs_raw.copy()
    for col in df_subs.columns:
        df_subs[col] = df_subs[col].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    
    # Step 2. Treat placeholder nulls in all columns except cancellation_reason
    null_placeholders = {"", "NA", "null", "None"}
    for col in df_subs.columns:
        if col != "cancellation_reason":
            df_subs.loc[df_subs[col].isin(null_placeholders), col] = np.nan
    
    # Step 3. Normalization
    df_subs["name"] = df_subs["name"].apply(lambda x: str(x).title() if pd.notna(x) else "")
    def clean_phone(p):
        if pd.isna(p): return ""
        digits = "".join(c for c in str(p) if c.isdigit())
        return digits[-10:] if len(digits) >= 10 else digits
    df_subs["phone"] = df_subs["phone"].apply(clean_phone)
    
    def clean_contract(c):
        if pd.isna(c): return ""
        cleaned = str(c).lower().replace(" ", "-")
        if "mnth" in cleaned: return "month-to-month"
        return cleaned
    df_subs["contract"] = df_subs["contract"].apply(clean_contract)
    df_subs["city"] = df_subs["city"].apply(lambda x: str(x).title() if pd.notna(x) else "")
    
    # Step 4. Drop duplicates
    num_before_dups = len(df_subs)
    df_subs_exact = df_subs.drop_duplicates(keep="first").copy()
    exact_duplicates_dropped = num_before_dups - len(df_subs_exact)
    
    df_subs_exact.loc[:, "temp_idx"] = range(len(df_subs_exact))
    df_subs_sorted = df_subs_exact.sort_values(by=["subscriber_id", "last_updated", "temp_idx"], ascending=[True, True, True])
    df_subs_unique = df_subs_sorted.drop_duplicates(subset=["subscriber_id"], keep="last")
    stale_key_duplicates_dropped = len(df_subs_exact) - len(df_subs_unique)
    
    df_subs = df_subs_unique.drop(columns=["temp_idx"])
    
    # Step 5. Reject invalid plan_id
    # track why rejected
    rejected_subs_count = 0
    keep_mask = []
    for idx, row in df_subs.iterrows():
        pid = row["plan_id"]
        if pd.isna(pid) or str(pid).strip() in null_placeholders:
            rejected_rows.append({"entity": "subscriber", "record_id": row["subscriber_id"], "reason": "missing_plan_id"})
            rejected_subs_count += 1
            keep_mask.append(False)
        elif pid not in valid_plans:
            rejected_rows.append({"entity": "subscriber", "record_id": row["subscriber_id"], "reason": "unknown_plan_id"})
            rejected_subs_count += 1
            keep_mask.append(False)
        else:
            keep_mask.append(True)
    df_subs = df_subs[keep_mask]
    
    # Step 6. Numeric conversions & bounds
    tenure_orig_missing = df_subs["tenure_months"].isna()
    charges_orig_missing = df_subs["monthly_charges_inr"].isna()
    calls_orig_missing = df_subs["support_calls_30d"].isna()
    
    df_subs["tenure_months"] = pd.to_numeric(df_subs["tenure_months"], errors="coerce")
    df_subs["monthly_charges_inr"] = pd.to_numeric(df_subs["monthly_charges_inr"], errors="coerce")
    df_subs["support_calls_30d"] = pd.to_numeric(df_subs["support_calls_30d"], errors="coerce")
    
    df_subs.loc[(df_subs["tenure_months"] < 1) | (df_subs["tenure_months"] > 72), "tenure_months"] = np.nan
    df_subs.loc[df_subs["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = np.nan
    
    # Step 7. Imputation
    df_subs["tenure_months_imputed"] = tenure_orig_missing | df_subs["tenure_months"].isna()
    df_subs["monthly_charges_inr_imputed"] = charges_orig_missing | df_subs["monthly_charges_inr"].isna()
    df_subs["support_calls_30d_imputed"] = calls_orig_missing | df_subs["support_calls_30d"].isna()
    
    imputed_tenure_months = int(df_subs["tenure_months_imputed"].sum())
    imputed_support_calls_30d = int(df_subs["support_calls_30d_imputed"].sum())
    
    tenure_median = df_subs["tenure_months"].median()
    df_subs["tenure_months"] = df_subs["tenure_months"].fillna(tenure_median)
    
    calls_median = df_subs["support_calls_30d"].median()
    df_subs["support_calls_30d"] = df_subs["support_calls_30d"].fillna(calls_median)
    
    plan_medians = df_subs.groupby("plan_id")["monthly_charges_inr"].median().to_dict()
    imputed_monthly_charges_inr = 0
    new_charges = []
    for idx, row in df_subs.iterrows():
        if pd.isna(row["monthly_charges_inr"]):
            new_charges.append(plan_medians.get(row["plan_id"], 0.0))
            imputed_monthly_charges_inr += 1
        else:
            new_charges.append(row["monthly_charges_inr"])
    df_subs["monthly_charges_inr"] = new_charges
    
    # Step 8. signup_date processing
    signup_parsed = pd.to_datetime(df_subs["signup_date"], errors="coerce")
    df_subs["signup_date_invalid"] = signup_parsed.isna() & (df_subs["signup_date"].notna() & (df_subs["signup_date"].str.strip() != ""))
    signup_date_invalid_flagged = int(df_subs["signup_date_invalid"].sum())
    df_subs["signup_date"] = signup_parsed.dt.strftime("%Y-%m-%d").fillna("")
    
    # Step 9. billing_mismatch validation
    total_billed = pd.to_numeric(df_subs["total_billed_inr"], errors="coerce")
    expected_billed = df_subs["tenure_months"] * df_subs["monthly_charges_inr"]
    df_subs["billing_mismatch"] = (~df_subs["tenure_months_imputed"]) & (~df_subs["monthly_charges_inr_imputed"]) & (np.abs(total_billed - expected_billed) > 1e-5)
    billing_mismatch_flagged = int(df_subs["billing_mismatch"].sum())
    
    # Cast numeric and boolean columns correctly
    df_subs["tenure_months"] = df_subs["tenure_months"].astype(int)
    df_subs["support_calls_30d"] = df_subs["support_calls_30d"].astype(int)
    df_subs["churned"] = pd.to_numeric(df_subs["churned"], errors="coerce").fillna(0).astype(int)
    df_subs["retention_offer_declined"] = pd.to_numeric(df_subs["retention_offer_declined"], errors="coerce").fillna(0).astype(int)
    df_subs["autopay"] = df_subs["autopay"].fillna("")
    df_subs["cancellation_reason"] = df_subs["cancellation_reason"].fillna("")
    
    # Sort by subscriber_id
    df_subs = df_subs.sort_values(by="subscriber_id").reset_index(drop=True)
    
    sub_cols = [
        "subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
        "monthly_charges_inr", "support_calls_30d", "autopay", "signup_date", "cancellation_reason",
        "retention_offer_declined", "churned", "tenure_months_imputed", "monthly_charges_inr_imputed",
        "support_calls_30d_imputed", "billing_mismatch", "signup_date_invalid"
    ]
    df_subs = df_subs[sub_cols]
    
    # Write clean subscribers
    os.makedirs("data/clean", exist_ok=True)
    df_subs.to_csv("data/clean/subscribers.csv", index=False)
    subscribers_out = len(df_subs)
    
    # Clean tickets
    clean_sub_ids = set(df_subs["subscriber_id"])
    
    df_tickets = df_tickets_raw.copy()
    # filter tickets by subscribers
    ticket_keep_mask = df_tickets["subscriber_id"].isin(clean_sub_ids)
    rejected_tickets = int((~ticket_keep_mask).sum())
    
    # record rejected tickets
    for idx, row in df_tickets[~ticket_keep_mask].iterrows():
        rejected_rows.append({"entity": "ticket", "record_id": row["ticket_id"], "reason": "orphan_subscriber"})
    
    df_tickets = df_tickets[ticket_keep_mask].copy()
    
    # parse created_at to ISO standard format
    df_tickets["created_at" ] = pd.to_datetime(df_tickets["created_at"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    
    # handle resolution_hours
    df_tickets["resolution_hours"] = pd.to_numeric(df_tickets["resolution_hours"], errors="coerce")
    df_tickets["resolution_hours"] = df_tickets["resolution_hours"].apply(lambda x: f"{x:.1f}" if pd.notna(x) else "")
    
    # Sort by ticket_id
    df_tickets = df_tickets.sort_values(by="ticket_id").reset_index(drop=True)
    ticket_cols = ["ticket_id", "subscriber_id", "created_at", "category", "channel", "priority", "city", "agent_id", "resolution_hours", "text"]
    df_tickets = df_tickets[ticket_cols]
    df_tickets.to_csv("data/clean/tickets.csv", index=False)
    tickets_out = len(df_tickets)
    
    # Clean usage rows
    df_usage = df_usage_raw.copy()
    usage_keep_mask = df_usage["subscriber_id"].isin(clean_sub_ids)
    rejected_usage_rows = int((~usage_keep_mask).sum())
    
    # record rejected usage rows
    for idx, row in df_usage[~usage_keep_mask].iterrows():
        record_id = f"{row["subscriber_id"]}|{row["month"]}"
        rejected_rows.append({"entity": "monthly_usage", "record_id": record_id, "reason": "orphan_subscriber"})
    
    df_usage = df_usage[usage_keep_mask].copy()
    df_usage["data_gb"] = pd.to_numeric(df_usage["data_gb"]).round(1)
    df_usage = df_usage.sort_values(by=["subscriber_id", "month"]).reset_index(drop=True)
    df_usage = df_usage[["subscriber_id", "month", "data_gb"]]
    df_usage.to_csv("data/clean/monthly_usage.csv", index=False)
    usage_rows_out = len(df_usage)
    
    # Write rejected_rows.csv
    df_rejected = pd.DataFrame(rejected_rows)
    os.makedirs("outputs", exist_ok=True)
    df_rejected.to_csv("outputs/rejected_rows.csv", index=False)
    
    # Compute verification hashes
    with open("data/clean/subscribers.csv", "rb") as f:
        sha256 = hashlib.sha256(f.read()).hexdigest()
    
    # Collect and return metrics
    metrics = {
        "exact_duplicates_dropped": int(exact_duplicates_dropped),
        "stale_key_duplicates_dropped": int(stale_key_duplicates_dropped),
        "rejected_subscribers": int(rejected_subs_count),
        "imputed_tenure_months": int(imputed_tenure_months),
        "imputed_monthly_charges_inr": int(imputed_monthly_charges_inr),
        "imputed_support_calls_30d": int(imputed_support_calls_30d),
        "billing_mismatch_flagged": int(billing_mismatch_flagged),
        "signup_date_invalid_flagged": int(signup_date_invalid_flagged),
        "subscribers_out": int(subscribers_out),
        "tickets_out": int(tickets_out),
        "usage_rows_out": int(usage_rows_out),
        "rejected_tickets": int(rejected_tickets),
        "rejected_usage_rows": int(rejected_usage_rows),
        "sha256": sha256
    }
    return metrics

if __name__ == "__main__":
    # Run 1
    metrics1 = run_pipeline()
    # Run 2
    metrics2 = run_pipeline()
    
    clean_log = {
        "exact_duplicates_dropped": metrics1["exact_duplicates_dropped"],
        "stale_key_duplicates_dropped": metrics1["stale_key_duplicates_dropped"],
        "rejected_subscribers": metrics1["rejected_subscribers"],
        "imputed_tenure_months": metrics1["imputed_tenure_months"],
        "imputed_monthly_charges_inr": metrics1["imputed_monthly_charges_inr"],
        "imputed_support_calls_30d": metrics1["imputed_support_calls_30d"],
        "billing_mismatch_flagged": metrics1["billing_mismatch_flagged"],
        "signup_date_invalid_flagged": metrics1["signup_date_invalid_flagged"],
        "subscribers_out": metrics1["subscribers_out"],
        "tickets_out": metrics1["tickets_out"],
        "usage_rows_out": metrics1["usage_rows_out"],
        "rejected_tickets": metrics1["rejected_tickets"],
        "rejected_usage_rows": metrics1["rejected_usage_rows"],
        "sha256_run1": metrics1["sha256"],
        "sha256_run2": metrics2["sha256"]
    }
    
    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(clean_log, f, indent=2)
    print("Completed pipelines and wrote outputs/clean_log.json successfully.")
