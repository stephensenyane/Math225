"""Task 5 - Adaptive optimizers (Momentum, Adam) vs gradient descent

Reads data/pa_livability.csv. Run from any folder:
    python task5_adaptive_optimizers.py
"""
import os

import numpy as np
import matplotlib.pyplot as plt

from common import OUT, add_intercept, eigen_range, iters_to_target, load, mse, ols, optimize

names, types, X_raw, y = load()
Xb = add_intercept(X_raw)
mse_ols = mse(Xb, y, ols(Xb, y))                # closed-form reference
TARGET = 1.01 * mse_ols                         # "converged" = within 1% of OLS

# Momentum:  v <- beta*v + grad;         w <- w - eta*v
# Adam:      m <- b1*m + (1-b1)*grad
#            v <- b2*v + (1-b2)*grad^2
#            w <- w - eta * (m/(1-b1^k)) / (sqrt(v/(1-b2^k)) + eps)
# (implemented in common.optimize)

L, _ = eigen_range(Xb)
runs = [("Gradient descent", "gd",       1.0 / L),
        ("Momentum",         "momentum", 0.5 / L),
        ("Adam",             "adam",     0.05)]

print(f"{'Method':<18}{'Final MSE':>12}{'Iterations':>12}{'Iters to 1% OLS':>18}")
print(f"{'Closed-form OLS':<18}{mse_ols:>12.4f}{'-':>12}{'-':>18}")
fig, ax = plt.subplots(figsize=(8, 4.5))
for name, method, eta in runs:
    _, history, k = optimize(Xb, y, method, eta)
    hit = iters_to_target(history, TARGET)
    print(f"{name:<18}{history[-1]:>12.4f}{k:>12}"
          f"{(str(hit) if hit is not None else 'not reached'):>18}")
    ax.plot(history, label=name)

ax.axhline(mse_ols, color="k", ls=":", label=f"OLS optimum ({mse_ols:.2f})")
ax.set_xscale("symlog", linthresh=1); ax.set_xlim(left=0); ax.set_yscale("log")
ax.set_xlabel("Iteration"); ax.set_ylabel("MSE (log)")
ax.set_title("Task 5 - Momentum and Adam vs gradient descent")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "task5_adaptive_comparison.png"), dpi=150)
plt.close(fig)
print("\nSaved outputs/task5_adaptive_comparison.png")
