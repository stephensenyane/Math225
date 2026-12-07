"""
Correlation matrix WITHOUT NumPy - pure Python (csv + math only).

Pearson correlation between two variables a and b:

              sum_i (a_i - mean_a)(b_i - mean_b)
    r(a,b) = --------------------------------------------
             sqrt( sum_i (a_i-mean_a)^2 * sum_i (b_i-mean_b)^2 )

Reads data/pa_livability.csv. Run from any folder:
    python correlation_matrix_pure.py
"""
import csv
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "pa_livability.csv")

# ---------------------------------------------------------------------------
# 1. Read the numeric columns from the CSV (skip the two text columns)
# ---------------------------------------------------------------------------
with open(DATA, newline="") as f:
    reader = csv.reader(f)
    header = next(reader)                      # first row = column names
    rows = list(reader)

# Use the 8 predictors (CSV columns 2-9) plus the livability score (last column).
# The 4 middle columns (poverty/uninsured/broadband/rentburden) are the pieces
# that build the score, so we skip them here to match the model's variables.
use = list(range(2, 10)) + [len(header) - 1]
labels = [header[c] for c in use]              # 9 variable names
columns = [[] for _ in labels]                 # one list per variable
for row in rows:
    for j, c in enumerate(use):
        columns[j].append(float(row[c]))

n = len(rows)


# ---------------------------------------------------------------------------
# 2. Helper functions
# ---------------------------------------------------------------------------
def mean(x):
    return sum(x) / len(x)


def correlation(a, b):
    ma, mb = mean(a), mean(b)
    cov = sum((a[i] - ma) * (b[i] - mb) for i in range(len(a)))   # numerator
    var_a = sum((a[i] - ma) ** 2 for i in range(len(a)))
    var_b = sum((b[i] - mb) ** 2 for i in range(len(b)))
    return cov / math.sqrt(var_a * var_b)


# ---------------------------------------------------------------------------
# 3. Build the correlation matrix (one r for every pair of variables)
# ---------------------------------------------------------------------------
k = len(columns)
R = [[correlation(columns[i], columns[j]) for j in range(k)] for i in range(k)]


# ---------------------------------------------------------------------------
# 4. Print it as a labeled table
# ---------------------------------------------------------------------------
short = ["Inc", "Rent", "HomeV", "Unemp", "Comm", "BA+", "Dens", "Own", "Score"]

print(f"Correlation matrix ({n} places)\n")
print(" " * 8 + "".join(f"{s:>8}" for s in short))
for i in range(k):
    print(f"{short[i]:<8}" + "".join(f"{R[i][j]:>8.2f}" for j in range(k)))
