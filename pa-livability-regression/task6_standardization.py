"""Task 6 - Standardization study

Standardize every variable (z = (x - mean) / std), run standard gradient
descent on the standardized data, and compare its convergence with gradient
descent on the raw data to show why standardization helps.

Reads data/pa_livability.csv. Run from any folder:
    python task6_standardization.py
"""
import os

import numpy as np
import matplotlib.pyplot as plt

from common import (OUT, add_intercept, eigen_range, iters_to_target, load, mse, ols,
                    optimize, standardize)

names, types, X_raw, y = load()

# RAW data (for comparison)
Xb = add_intercept(X_raw)
mse_ols = mse(Xb, y, ols(Xb, y))                # optimal MSE
TARGET = 1.01 * mse_ols
L_raw, mu_raw = eigen_range(Xb)
_, hist_raw, iters_raw = optimize(Xb, y, "gd", 1.0 / L_raw)
hit_raw = iters_to_target(hist_raw, TARGET)

# STANDARDIZED data:  z = (x - mean) / std  for every predictor AND for y
Xbz = add_intercept(standardize(X_raw))
yz = standardize(y)
L_std, mu_std = eigen_range(Xbz)
_, hist_std_z, iters_std = optimize(Xbz, yz, "gd", 1.0 / L_std)
# convert the standardized MSE back to original score units so the two
# histories are on the same scale: MSE_original = MSE_standardized * std(y)^2
hist_std = hist_std_z * y.std() ** 2
hit_std = iters_to_target(hist_std, TARGET)

cond_raw = L_raw / mu_raw
cond_std = L_std / mu_std


def show(hit):
    return hit if hit is not None else "not reached"


print("STANDARDIZATION STUDY (standard gradient descent)")
print(f"{'':<14}{'cond. number':>14}{'iters run':>12}{'iters to 1%':>14}{'final MSE':>12}")
print(f"{'Raw data':<14}{cond_raw:>14.3e}{iters_raw:>12}{show(hit_raw):>14}{hist_raw[-1]:>12.4f}")
print(f"{'Standardized':<14}{cond_std:>14.3e}{iters_std:>12}{show(hit_std):>14}{hist_std[-1]:>12.4f}")
print(f"\nOptimal (OLS) MSE = {mse_ols:.4f}")

raw_result = ("never gets within 1% of the optimum" if hit_raw is None
              else f"needs {hit_raw:,} iterations to get within 1%")
print(f"""
WHY STANDARDIZATION HELPS
-------------------------
Gradient descent's speed depends on the CONDITION NUMBER of the Hessian
(the ratio of its largest to smallest eigenvalue).

  - Raw data:        condition number ~ {cond_raw:,.0f}. The features have wildly
                     different scales (home value in hundreds, unemployment in
                     single digits), so the loss surface is a long, narrow
                     valley. The largest eigenvalue forces a tiny learning rate,
                     while the smallest eigenvalue means progress along the
                     flat direction is painfully slow.
                     Result: GD {raw_result}.

  - Standardized:    condition number ~ {cond_std:.0f}. Every variable now has mean 0 and
                     std 1, so the valley becomes nearly circular. GD can take a
                     much larger stable step and gets within 1% of the optimum
                     in {show(hit_std)} iterations.

Standardization does not change the regression solution - only how quickly an
iterative optimizer reaches it.
""")

# Plot: raw vs standardized GD
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(hist_raw, "--", color="#888888", label="GD on raw data")
ax.plot(hist_std, "-", color="#257de0", label="GD on standardized data")
ax.axhline(mse_ols, color="k", ls=":", label=f"OLS optimum ({mse_ols:.2f})")
ax.set_xscale("symlog", linthresh=1); ax.set_xlim(left=0); ax.set_yscale("log")
ax.set_xlabel("Iteration"); ax.set_ylabel("MSE (log scale)")
ax.set_title("Task 6 - Standardization speeds up gradient descent")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "task6_standardization.png"), dpi=150)
plt.close(fig)
print("Saved outputs/task6_standardization.png")
