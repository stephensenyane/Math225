"""Task 3 - Gradient descent

Reads data/pa_livability.csv. Run from any folder:
    python task3_gradient_descent.py
"""
import os

import numpy as np
import matplotlib.pyplot as plt

from common import OUT, add_intercept, eigen_range, iters_to_target, load, mse, ols, optimize

names, types, X_raw, y = load()
Xb = add_intercept(X_raw)
mse_ols = mse(Xb, y, ols(Xb, y))                # closed-form reference
TARGET = 1.01 * mse_ols                         # "converged" = within 1% of OLS

# Update:  w <- w - eta * grad(w),  grad(w) = (2/n) X^T (Xw - y)
# Stable when eta < 2 / lambda_max(H), H = (2/n) X^T X.  Use eta = 1/lambda_max.
L, mu = eigen_range(Xb)
eta = 1.0 / L
print(f"Condition number of H = {L / mu:.3e}")
print(f"Learning rate eta     = {eta:.3e}\n")

w, history, k = optimize(Xb, y, "gd", eta)
hit = iters_to_target(history, TARGET)

print("GRADIENT DESCENT")
print(f"Iterations run     : {k}")
print(f"Final MSE          : {history[-1]:.4f}")
print(f"OLS (optimal) MSE  : {mse_ols:.4f}")
print(f"Iters to within 1% : {hit if hit is not None else 'not reached'}")

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(history, label="Gradient descent")
ax.axhline(mse_ols, color="k", ls=":", label=f"OLS optimum ({mse_ols:.2f})")
ax.set_xscale("symlog", linthresh=1); ax.set_xlim(left=0); ax.set_yscale("log")
ax.set_xlabel("Iteration"); ax.set_ylabel("MSE (log)")
ax.set_title("Task 3 - Gradient descent")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "task3_gradient_descent.png"), dpi=150)
plt.close(fig)
print("\nSaved outputs/task3_gradient_descent.png")
