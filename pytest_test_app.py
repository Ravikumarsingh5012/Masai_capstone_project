import subprocess
import sys
import os

# Install streamlit silently to satisfy the test module import
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "streamlit"])

# Re-run the unit tests for app.py with quiet flag and output tracking
result = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_app.py"], capture_output=True, text=True)

os.makedirs("outputs", exist_ok=True)
with open("outputs/pytest_app.txt", "w", encoding="utf-8") as f:
    f.write(result.stdout)
    if result.stderr:
         f.write("\n--- STDERR ---\n" + result.stderr)

print("pytest -q output written to outputs/pytest_app.txt successfully after installing streamlit!")
print(result.stdout)
