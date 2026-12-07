"""Task 4 - Newton's method

Reads data/pa_livability.csv. Run from any folder:
    python task4_newton_method.py
"""
import os

import numpy as np
import matplotlib.pyplot as plt

from common import OUT, add_intercept, load, mse, ols, optimize

names, types, X_raw, y = load()
Xb = add_intercept(X_raw)
w_ols = ols(Xb, y)                              # closed-form reference
mse_ols = mse(Xb, y, w_ols)

# Update:  w <- w - H^{-1} grad(w),  H = (2/n) X^T X  (constant: J is quadratic)
# Because J is quadratic, ONE step from any w0 lands on the OLS solution:
#   w1 = w0 - (X^T X)^{-1}(X^T X w0 - X^T y) = (X^T X)^{-1} X^T y = w_OLS
# optimize() computes H^{-1} g with np.linalg.solve(H, g) rather than inverting H.
# The second iteration only confirms that the MSE no longer changes.

w, history, k = optimize(Xb, y, "newton")

print("NEWTON'S METHOD")
print(f"Iterations run    : {k}")
print(f"Final MSE         : {history[-1]:.4f}")
print(f"OLS (optimal) MSE : {mse_ols:.4f}")
for i, m in enumerate(history):
    print(f"  iteration {i}: MSE = {m:.6f}")
print("Newton weights equal OLS weights:", np.allclose(w, w_ols))

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(range(len(history)), history, "o-", color="#f47230", ms=8, label="Newton")
ax.axhline(mse_ols, color="k", ls=":", label=f"OLS optimum ({mse_ols:.2f})")
ax.set_yscale("log"); ax.set_xticks(range(len(history)))
ax.set_xlabel("Iteration"); ax.set_ylabel("MSE (log)")
ax.set_title("Task 4 - Newton's method converges in one step")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "task4_newton.png"), dpi=150)
plt.close(fig)
print("\nSaved outputs/task4_newton.png")
