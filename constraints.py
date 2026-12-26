import sqlite3
import pandas as pd
import os

def run_constraint_tests():
    con = sqlite3.connect('data/care.db')
    con.execute('PRAGMA foreign_keys = ON')

    results = []

    # Test 1: fk_unknown_plan
    try:
        con.execute("""
            INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, support_calls_30d, autopay, signup_date, cancellation_reason, retention_offer_declined, churned)
            VALUES ('S9991', 'Test User', '9999999901', 'Delhi', 'P99', 'month-to-month', 12, 500, 0, 1, '2026-01-01', NULL, 0, 0)
        """)
        results.append({'test': 'fk_unknown_plan', 'raised': 'false', 'message': 'No error raised'})
    except sqlite3.IntegrityError as e:
        results.append({'test': 'fk_unknown_plan', 'raised': 'true', 'message': str(e)})
    finally:
        con.rollback()

    # Test 2: pk_duplicate
    try:
        con.execute("""
            INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, support_calls_30d, autopay, signup_date, cancellation_reason, retention_offer_declined, churned)
            VALUES ('S0001', 'Test User', '9999999902', 'Delhi', 'P01', 'month-to-month', 12, 500, 0, 1, '2026-01-01', NULL, 0, 0)
        """)
        results.append({'test': 'pk_duplicate', 'raised': 'false', 'message': 'No error raised'})
    except sqlite3.IntegrityError as e:
        results.append({'test': 'pk_duplicate', 'raised': 'true', 'message': str(e)})
    finally:
        con.rollback()

    # Test 3: unique_phone
    existing_phone = con.execute("SELECT phone FROM subscribers LIMIT 1").fetchone()[0]
    try:
        con.execute(f"""
            INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, support_calls_30d, autopay, signup_date, cancellation_reason, retention_offer_declined, churned)
            VALUES ('S9992', 'Test User', '{existing_phone}', 'Delhi', 'P01', 'month-to-month', 12, 500, 0, 1, '2026-01-01', NULL, 0, 0)
        """)
        results.append({'test': 'unique_phone', 'raised': 'false', 'message': 'No error raised'})
    except sqlite3.IntegrityError as e:
        results.append({'test': 'unique_phone', 'raised': 'true', 'message': str(e)})
    finally:
        con.rollback()

    # Test 4: not_null_name
    try:
        con.execute("""
            INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, support_calls_30d, autopay, signup_date, cancellation_reason, retention_offer_declined, churned)
            VALUES ('S9993', NULL, '9999999903', 'Delhi', 'P01', 'month-to-month', 12, 500, 0, 1, '2026-01-01', NULL, 0, 0)
        """)
        results.append({'test': 'not_null_name', 'raised': 'false', 'message': 'No error raised'})
    except sqlite3.IntegrityError as e:
        results.append({'test': 'not_null_name', 'raised': 'true', 'message': str(e)})
    finally:
        con.rollback()

    # Test 5: fk_unknown_subscriber S9999 does not exist in subscribers table
    try:
        con.execute("""
            INSERT INTO tickets (ticket_id, subscriber_id, created_at, category, channel, priority, city, agent_id, resolution_hours, text)
            VALUES ('T9999', 'S9999', '2026-08-02T10:00:00', 'billing', 'app', 'Low', 'Delhi', 'A01', 5.0, 'Problem description')
        """)
        results.append({'test': 'fk_unknown_subscriber', 'raised': 'false', 'message': 'No error raised'})
    except sqlite3.IntegrityError as e:
        results.append({'test': 'fk_unknown_subscriber', 'raised': 'true', 'message': str(e)})
    finally:
        con.rollback()

    # Test 6: defaults
    try:
        con.execute("""
            INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, autopay, signup_date, cancellation_reason, retention_offer_declined, churned)
            VALUES ('S9994', 'Default Tester', '9999999904', 'Delhi', 'P01', 'month-to-month', 12, 500, 1, '2026-01-01', NULL, 0, 0)
        """)
        row = con.execute("SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9994'").fetchone()
        country, support_calls_30d = row[0], row[1]
        results.append({'test': 'defaults', 'raised': 'false', 'message': f'country={country};support_calls_30d={support_calls_30d}'})
    except Exception as e:
        results.append({'test': 'defaults', 'raised': 'true', 'message': str(e)})
    finally:
        con.rollback()

    con.close()

    # Save to CSV
    df = pd.DataFrame(results)
    os.makedirs('outputs', exist_ok=True)
    df.to_csv('outputs/constraint_tests.csv', index=False)
    display(df)

run_constraint_tests()
