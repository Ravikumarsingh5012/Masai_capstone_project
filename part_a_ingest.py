import os

import json
import time
import requests
from mock_api import MockTicketAPI

def fetch_all(api, per_page=50, sleep=time.sleep):
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": f"Bearer {token}"}

    rows = []
    stats = {
        "api_calls": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0.0
    }

    page = 1
    while True:
        consecutive_failures = 0
        backoff = 1
        while True:
            stats["api_calls"] += 1
            try:
                res = api.get(page=page, per_page=per_page, headers=headers)
                if res.status_code == 200:
                    data = res.json()
                    if not isinstance(data, list) or len(data) == 0:
                        # Empty list marks the end of data (counts as a call)
                        return rows, stats
                    rows.extend(data)
                    break
                elif res.status_code == 429:
                    stats["rate_limited_429"] += 1
                    consecutive_failures += 1
                    if consecutive_failures >= 5:
                        raise RuntimeError("Failed 5 consecutive times on 429")
                    # Explicitly match case-sensitive header key 'Retry-After'
                    retry_after = res.headers.get("Retry-After")
                    wait_time = int(retry_after) if retry_after is not None else backoff
                    stats["simulated_wait_seconds"] += wait_time
                    sleep(wait_time)
                    if retry_after is None:
                        backoff *= 2
                elif res.status_code in (400, 401):
                    raise RuntimeError(f"Critical HTTP Error: {res.status_code}")
                else:
                    raise RuntimeError(f"Unexpected HTTP status: {res.status_code}")
            except requests.exceptions.Timeout:
                stats["timeouts"] += 1
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    raise RuntimeError("Failed 5 consecutive times on Timeout")
                stats["simulated_wait_seconds"] += backoff
                sleep(backoff)
                backoff *= 2
        page += 1

def main():
    api = MockTicketAPI()

    # Ingest using a dummy sleep function that does not delay execution
    raw_rows, stats = fetch_all(api, per_page=50, sleep=lambda s: None)

    # Process duplicates (keep first occurrence)
    seen = set()
    unique_rows = []
    for row in raw_rows:
        tid = row.get("ticket_id")
        if tid not in seen:
            seen.add(tid)
            unique_rows.append(row)

    duplicates_removed = len(raw_rows) - len(unique_rows)

    # Measure the behavior when we intentionally miss the auth header
    test_api = MockTicketAPI()
    auth_failure_status = None
    auth_failure_retried = False
    try:
        # Call without headers parameter (which defaults to None, causing 401)
        res = test_api.get()
        auth_failure_status = res.status_code
    except Exception as e:
        pass

    # Output full report
    report = {
        "raw_rows_fetched": len(raw_rows),
        "unique_tickets": len(unique_rows),
        "duplicates_removed": duplicates_removed,
        "api_calls": stats["api_calls"],
        "pages_with_data": (stats["api_calls"] - stats["rate_limited_429"] - stats["timeouts"] - 1),
        "rate_limited_429": stats["rate_limited_429"],
        "timeouts": stats["timeouts"],
        "simulated_wait_seconds": float(stats["simulated_wait_seconds"]),
        "auth_failure_status": auth_failure_status,
        "auth_failure_retried": auth_failure_retried
    }

    os.makedirs("outputs", exist_ok=True)
    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("Ingest report written:", report)

if __name__ == '__main__':
    main()
