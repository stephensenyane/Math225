"""Verification on toy data: check that every method finds the right answer
on small synthetic data sets where the correct answer is known in advance.

Part A - a 4-point data set that lies exactly on y = 1 + 2x. The closed-form
         solution must return w = [1, 2] and MSE = 0 (checkable by hand).
Part B - 100 points from y = 3 + 2*x1 - 1*x2 + noise. Every iterative method
         must reach the same weights and MSE as the closed-form solution.

Run from any folder:
    python toy_verification.py
"""
import os

import numpy as np
import matplotlib.pyplot as plt

from common import OUT, add_intercept, eigen_range, iters_to_target, mse, ols, optimize

# Part A: hand-checkable closed-form example
x = np.array([0.0, 1.0, 2.0, 3.0])
y = 1 + 2 * x
X = add_intercept(x[:, None])
print("PART A - 4 points on y = 1 + 2x")
print("X^T X =", (X.T @ X).tolist(), "  X^T y =", (X.T @ y).tolist())
w = ols(X, y)
print(f"Closed-form w = [{w[0]:.6f}, {w[1]:.6f}]   (expected [1, 2])")
print(f"MSE = {mse(X, y, w):.2e}   (expected 0)")
for method in ["gd", "newton", "momentum", "adam"]:
    L, _ = eigen_range(X)
    lr = {"gd": 1 / L, "momentum": 0.5 / L, "adam": 0.05, "newton": None}[method]
    w_m, hist, k = optimize(X, y, method, lr, tol=1e-14)
    print(f"  {method:<9} w = [{w_m[0]:.4f}, {w_m[1]:.4f}]  after {k} iterations")

# Part B: noisy synthetic data, iterative methods vs closed form
rng = np.random.default_rng(42)
n = 100
w_true = np.array([3.0, 2.0, -1.0])
X2 = add_intercept(rng.normal(size=(n, 2)))
y2 = X2 @ w_true + rng.normal(scale=0.5, size=n)

w_cf = ols(X2, y2)
mse_cf = mse(X2, y2, w_cf)
L, mu = eigen_range(X2)
target = 1.01 * mse_cf

print(f"\nPART B - {n} points from y = 3 + 2*x1 - 1*x2 + noise (std 0.5)")
print(f"True weights          : {w_true}")
print(f"Condition number of H : {L / mu:.2f}")
print(f"\n{'Method':<16}{'w0':>9}{'w1':>9}{'w2':>9}{'MSE':>10}{'iters':>7}"
      f"{'to 1%':>7}{'max |w - w_cf|':>16}")
print(f"{'Closed-form OLS':<16}{w_cf[0]:>9.4f}{w_cf[1]:>9.4f}{w_cf[2]:>9.4f}{mse_cf:>10.5f}"
      f"{'-':>7}{'-':>7}{'-':>16}")

runs = [("Gradient descent", "gd", 1.0 / L),
        ("Newton", "newton", None),
        ("Momentum", "momentum", 0.5 / L),
        ("Adam", "adam", 0.05)]
fig, ax = plt.subplots(figsize=(8, 4.5))
for name, method, lr in runs:
    w_m, hist, k = optimize(X2, y2, method, lr)
    hit = iters_to_target(hist, target)
    err = np.abs(w_m - w_cf).max()
    print(f"{name:<16}{w_m[0]:>9.4f}{w_m[1]:>9.4f}{w_m[2]:>9.4f}{hist[-1]:>10.5f}{k:>7}"
          f"{str(hit):>7}{err:>16.2e}")
    ax.plot(hist - mse_cf + 1e-16, label=name)

ax.set_xscale("symlog", linthresh=1); ax.set_xlim(left=0); ax.set_yscale("log")
ax.set_xlabel("Iteration"); ax.set_ylabel("MSE - optimal MSE (log)")
ax.set_title("Toy data - every method converges to the closed-form optimum")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "toy_verification.png"), dpi=150)
plt.close(fig)
print("\nSaved outputs/toy_verification.png")
