import os
import pandas as pd
import numpy as np

def main():
    # Read datasets
    df_subs = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    df_plans = pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)

    valid_plans = set(df_plans["plan_id"].unique())

    # Helper to check for "missing" values (empty after strip, or is NA, null, None)
    def is_missing_series(s):
        stripped = s.str.strip()
        return stripped.isin(["", "NA", "null", "None"])

    # 1. rows
    rows_count = len(df_subs)

    # 2. exact_duplicate_rows
    exact_duplicate_rows = df_subs.duplicated(keep="first").sum()

    # 3. key_duplicate_rows_after_exact
    # First drop exact duplicates
    df_dedup = df_subs.drop_duplicates(keep="first")
    key_duplicate_rows_after_exact = df_dedup.duplicated(subset=["subscriber_id"], keep="first").sum()

    # 4. missing_tenure_months
    missing_tenure_months = is_missing_series(df_subs["tenure_months"]).sum()

    # 5. missing_monthly_charges_inr
    missing_monthly_charges_inr = is_missing_series(df_subs["monthly_charges_inr"]).sum()

    # 6. missing_support_calls_30d
    missing_support_calls_30d = is_missing_series(df_subs["support_calls_30d"]).sum()

    # 7. missing_plan_id
    missing_plan_id = is_missing_series(df_subs["plan_id"]).sum()

    # 8. contract_distinct_raw
    contract_distinct_raw = df_subs["contract"].nunique()

    # 9. city_distinct_raw
    city_distinct_raw = df_subs["city"].nunique()

    # 10. tenure_out_of_range
    # Parse tenure
    def parse_int_safe(val):
        try:
            v_str = str(val).strip()
            if v_str in ("", "NA", "null", "None"):
                return np.nan
            return float(v_str)
        except ValueError:
            return np.nan

    tenure_parsed = df_subs["tenure_months"].apply(parse_int_safe)
    tenure_out_of_range = ((tenure_parsed < 1) | (tenure_parsed > 72)).sum()

    # 11. monthly_charges_not_positive
    charges_parsed = df_subs["monthly_charges_inr"].apply(parse_int_safe)
    monthly_charges_not_positive = (charges_parsed <= 0).sum()

    # 12. billing_total_mismatch
    # Compare total_billed_inr with tenure_months * monthly_charges_inr
    # Calculated only where tenure is in range [1, 72] and charges are > 0
    billed_parsed = df_subs["total_billed_inr"].apply(parse_int_safe)

    valid_mask = (
        tenure_parsed.notna() & (tenure_parsed >= 1) & (tenure_parsed <= 72) &
        charges_parsed.notna() & (charges_parsed > 0) &
        billed_parsed.notna()
    )

    expected_bill = tenure_parsed * charges_parsed
    # Find mismatches (where difference is non-zero, safely comparing floats)
    mismatch_mask = valid_mask & (np.abs(billed_parsed - expected_bill) > 1e-5)
    billing_total_mismatch = mismatch_mask.sum()

    # 13. unparseable_signup_date
    dates_converted = pd.to_datetime(df_subs["signup_date"], errors="coerce")
    unparseable_signup_date = (dates_converted.isna() & (df_subs["signup_date"].str.strip() != "")).sum()

    # 14. unknown_plan_id
    non_empty_plans = df_subs["plan_id"].str.strip()
    has_plan_mask = ~non_empty_plans.isin(["", "NA", "null", "None"])
    unknown_plan_id = (has_plan_mask & (~df_subs["plan_id"].isin(valid_plans))).sum()

    # Create audit report rows
    checks = [
        ("rows", rows_count),
        ("exact_duplicate_rows", exact_duplicate_rows),
        ("key_duplicate_rows_after_exact", key_duplicate_rows_after_exact),
        ("missing_tenure_months", missing_tenure_months),
        ("missing_monthly_charges_inr", missing_monthly_charges_inr),
        ("missing_support_calls_30d", missing_support_calls_30d),
        ("missing_plan_id", missing_plan_id),
        ("contract_distinct_raw", contract_distinct_raw),
        ("city_distinct_raw", city_distinct_raw),
        ("tenure_out_of_range", tenure_out_of_range),
        ("monthly_charges_not_positive", monthly_charges_not_positive),
        ("billing_total_mismatch", billing_total_mismatch),
        ("unparseable_signup_date", unparseable_signup_date),
        ("unknown_plan_id", unknown_plan_id)
    ]

    df_report = pd.DataFrame(checks, columns=["check", "value"])
    os.makedirs("outputs", exist_ok=True)
    df_report.to_csv("outputs/audit_report.csv", index=False)

    # Also display output
    print(df_report.to_string(index=False))

if __name__ == "__main__":
    main()
