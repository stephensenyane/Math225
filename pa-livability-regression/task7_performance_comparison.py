"""Task 7 - Performance comparison

Run every optimizer (gradient descent, Newton, Momentum, Adam) on both the raw
and the standardized data, collect final MSE and the number of iterations into
one table, visualize it, and analyze the result.

Reads data/pa_livability.csv. Run from any folder:
    python task7_performance_comparison.py
"""
import os

import numpy as np
import matplotlib.pyplot as plt

from common import (OUT, add_intercept, eigen_range, iters_to_target, load, mse, ols,
                    optimize, standardize)

names, types, X_raw, y = load()

# Build raw and standardized design matrices
Xb = add_intercept(X_raw)
Xbz = add_intercept(standardize(X_raw))
yz = standardize(y)
back = y.std() ** 2                     # standardized MSE -> score units

mse_ols = mse(Xb, y, ols(Xb, y))
TARGET = 1.01 * mse_ols
L_raw, mu_raw = eigen_range(Xb)
L_std, mu_std = eigen_range(Xbz)

# (label, data, target-y, method, learning rate, back-convert factor)
runs = [
    ("GD (raw)",        Xb,  y,  "gd",       1.0 / L_raw, 1.0),
    ("Newton (raw)",    Xb,  y,  "newton",   None,        1.0),
    ("Momentum (raw)",  Xb,  y,  "momentum", 0.5 / L_raw, 1.0),
    ("Adam (raw)",      Xb,  y,  "adam",     0.05,        1.0),
    ("GD (std)",        Xbz, yz, "gd",       1.0 / L_std, back),
    ("Newton (std)",    Xbz, yz, "newton",   None,        back),
    ("Momentum (std)",  Xbz, yz, "momentum", 0.5 / L_std, back),
    ("Adam (std)",      Xbz, yz, "adam",     0.05,        back),
]

# Run them all and build the results table
rows = []
for label, X, yy, method, lr, factor in runs:
    _, hist, iters_run = optimize(X, yy, method, lr)
    hist = hist * factor                                   # back to score units
    rows.append((label, hist[-1], iters_run, iters_to_target(hist, TARGET)))

print("PERFORMANCE COMPARISON")
print(f"{'Method':<16}{'Final MSE':>12}{'Iterations run':>16}{'Iters to 1% of OLS':>20}")
print(f"{'Closed-form OLS':<16}{mse_ols:>12.4f}{'(direct)':>16}{'-':>20}")
for label, final, iters_run, hit in rows:
    print(f"{label:<16}{final:>12.4f}{iters_run:>16}"
          f"{(str(hit) if hit is not None else 'not reached'):>20}")

# Visualize the table: final MSE and iterations side by side
labels = [r[0] for r in rows]
finals = [r[1] for r in rows]
converged = [r[3] is not None for r in rows]
# iterations to converge; if never converged, use the full run length
iters = [r[3] if c else r[2] for r, c in zip(rows, converged)]
xpos = np.arange(len(labels))
colors = ["#257de0" if c else "#cccccc" for c in converged]

fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))

a1.bar(xpos, finals, color=colors)
a1.axhline(mse_ols, color="k", ls=":", label=f"OLS optimum ({mse_ols:.2f})")
a1.set_ylabel("Final MSE"); a1.set_title("Final MSE by method")
a1.legend()

a2.bar(xpos, iters, color=colors)
for x, it, c in zip(xpos, iters, converged):
    a2.text(x, it, str(it) + ("" if c else "*"), ha="center", va="bottom", fontsize=8)
a2.set_yscale("log")
a2.set_ylabel("Iterations to converge (log)")
a2.set_title("Iterations to reach 1% of OLS\n(* = never converged; bar = full run)")

for a in (a1, a2):
    a.set_xticks(xpos, labels, rotation=40, ha="right")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "task7_performance_comparison.png"), dpi=150)
plt.close(fig)

# Analysis, built from the results above
raw_ok = [r[0].replace(" (raw)", "") for r in rows[:4] if r[3] is not None]
raw_fail = [r[0].replace(" (raw)", "") for r in rows[:4] if r[3] is None]
std_iters = [r[3] for r in rows[4:] if r[0] != "Newton (std)"]
std_all_ok = all(r[3] is not None for r in rows[4:])
raw_line = (f"only {' and '.join(raw_ok)} reach the optimum. "
            f"{' and '.join(raw_fail)} stall short" if raw_fail
            else "every method reaches the optimum, though slowly")

print(f"""
ANALYSIS
--------
- Newton's method is the clear winner: 1 step, on both raw and standardized
  data, because the least-squares objective is quadratic and Newton's quadratic
  model of it is exact.
- On RAW data, {raw_line}
  because the problem is badly conditioned (condition number ~ {L_raw / mu_raw:,.0f})
  and the usable learning rate is tiny.
- STANDARDIZATION fixes this. After scaling every variable to mean 0, std 1,
  the condition number drops to ~{L_std / mu_std:.0f} and {'every' if std_all_ok else 'not every'} method gets within 1%
  of the optimum ({', '.join(str(i) for i in std_iters if i is not None)} iterations for GD, Momentum, Adam).
- The closed-form OLS solution is exact and cheapest here because the problem
  is small (9 weights). Iterative optimizers like GD and Adam only become
  necessary when the data is too large to solve X^T X w = X^T y directly - which
  is the real-world setting (e.g. training neural networks).

Saved outputs/task7_performance_comparison.png""")
