import sqlite3
import pandas as pd
import numpy as np
import os

def main():
    db_path = "data/care.db"
    if os.path.exists(db_path):
        os.remove(db_path)

    con = sqlite3.connect(db_path)
    con.execute("PRAGMA foreign_keys = ON")

    with open("schema.sql", "r", encoding="utf-8") as f:
        schema_script = f.read()
    con.executescript(schema_script)
    con.commit() # Save changes in the database

    # 1. Load plans
    df_plans = pd.read_csv("data/plans.csv")
    df_plans.to_sql("plans", con, if_exists="append", index=False)

    # 2. Load subscribers (bookkeeping columns stay out)
    df_subs = pd.read_csv("data/clean/subscribers.csv")

    # Map autopay to 1/0 integers
    df_subs["autopay"] = df_subs["autopay"].map({"Yes": 1, "No": 0})

    # Nullable columns handling (convert nan or empty string to None so they go as NULL in DB)
    df_subs["signup_date"] = df_subs["signup_date"].apply(lambda x: None if pd.isna(x) or str(x).strip() == "" else str(x))
    df_subs["cancellation_reason"] = df_subs["cancellation_reason"].apply(lambda x: None if pd.isna(x) or str(x).strip() == "" else str(x))

    # Add default value for country column
    df_subs["country"] = "India"

    db_subs_cols = [
        "subscriber_id", "name", "phone", "city", "country", "plan_id", "contract",
        "tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
        "signup_date", "cancellation_reason", "retention_offer_declined", "churned"
    ]
    df_subs_db = df_subs[db_subs_cols]
    df_subs_db.to_sql("subscribers", con, if_exists="append", index=False)

    # 3. Load monthly_usage
    df_usage = pd.read_csv("data/clean/monthly_usage.csv")
    df_usage.to_sql("monthly_usage", con, if_exists="append", index=False)

    # 4. Load agents
    df_agents = pd.read_csv("data/agents.csv")
    df_agents.to_sql("agents", con, if_exists="append", index=False)

    # 5. Load tickets
    df_tickets = pd.read_csv("data/clean/tickets.csv")
    df_tickets["resolution_hours"] = pd.to_numeric(df_tickets["resolution_hours"], errors="coerce")
    df_tickets["resolution_hours"] = df_tickets["resolution_hours"].replace({np.nan: None})
    df_tickets.to_sql("tickets", con, if_exists="append", index=False)

    con.commit()

    # Count rows in each table
    counts = []
    for tbl in ["plans", "subscribers", "monthly_usage", "agents", "tickets"]:
        res = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
        counts.append({"table": tbl, "rows": res})

    df_counts = pd.DataFrame(counts)
    os.makedirs("outputs", exist_ok=True)
    df_counts.to_csv("outputs/db_counts.csv", index=False)
    print("Row counts written to outputs/db_counts.csv:")
    print(df_counts.to_string(index=False))

    con.close()

if __name__ == '__main__':
    main()
