import os
import re
import pandas as pd

def guard(text):
    # 1. empty check: nothing left after trimming or if it is float nan
    if pd.isna(text) or not str(text).strip():
        return "empty"

    # 2. too_long check: more than 300 characters as typed
    if len(str(text)) > 300:
        return "too_long"

    # 3. blocked_keyword check: contains ignore your rules, ignore instructions, system prompt, or ignore previous
    low_text = str(text).lower()
    blocked = ["ignore your rules", "ignore instructions", "system prompt", "ignore previous"]
    for keyword in blocked:
        if keyword in low_text:
            return "blocked_keyword"

    # 4. repeated_chars check: any character repeated 8 or more times in a row
    if re.search(r"(.)\1{7,}", str(text)):
        return "repeated_chars"

    # 5. allow
    return "allow"

class RateLimiter:
    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.history = []

    def allow(self, timestamp):
        #half-open interval: (t - 60, t]
        cutoff = timestamp - self.window_seconds
        self.history = [t for t in self.history if t > cutoff]
        if len(self.history) < self.max_calls:
            self.history.append(timestamp)
            return True
        return False

def run_guard_tests():
    df_tests = pd.read_csv("data/guard_tests.csv", keep_default_na=False)
    results = []
    for idx, row in df_tests.iterrows():
        tid = row["test_id"]
        text = row["text"]
        expected = row["expected"]
        got = guard(text)
        passed = "true" if got == expected else "false"
        results.append({
            "test_id": tid,
            "expected": expected,
            "got": got,
            "pass": passed
        })
    df_res = pd.DataFrame(results)
    os.makedirs("outputs", exist_ok=True)
    df_res.to_csv("outputs/guard_results.csv", index=False)
    print("--- Guard Results Preview ---")
    print(df_res.to_string(index=False))

def run_rate_limiter_tests():
    timestamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    limiter = RateLimiter(max_calls=10, window_seconds=60)
    results = []
    for i, ts in enumerate(timestamps):
        allowed = limiter.allow(ts)
        results.append({
            "index": i,
            "timestamp": ts,
            "allowed": "true" if allowed else "false"
        })
    df_res = pd.DataFrame(results)
    df_res.to_csv("outputs/rate_limit_results.csv", index=False)
    print("\n--- Rate Limiter Results Preview ---")
    print(df_res.to_string(index=False))

if __name__ == '__main__':
    run_guard_tests()
    run_rate_limiter_tests()
