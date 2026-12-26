import subprocess
import sys
import os
#  Run pytest suite to verify visual assertions
result = subprocess.run([sys.executable, "-m", "pytest", "-v", "tests/test_charts.py"], capture_output=True, text=True) # captures output as string format
print("STDOUT:\n", result.stdout)
print("STDERR:\n", result.stderr)

# Run pytest with quiet flag (-q) and save the output to the specified file
result = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_charts.py"], capture_output=True, text=True)

os.makedirs("outputs", exist_ok=True)
with open("outputs/pytest_charts.txt", "w", encoding="utf-8") as f:
    f.write(result.stdout)
    if result.stderr:
        f.write("\n--- STDERR ---\n" + result.stderr)

print("pytest -q output written to outputs/pytest_charts.txt successfully!")
# Display the contents of the file
with open("outputs/pytest_charts.txt", "r", encoding="utf-8") as f:
    print(f.read())
