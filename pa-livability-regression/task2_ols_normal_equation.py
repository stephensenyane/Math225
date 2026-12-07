"""Task 2 - Matrix formulation of OLS and the normal equation

Fits the closed-form OLS model, then checks how far its results can be trusted:
standard errors and multicollinearity, and out-of-sample (cross-validated) fit.

Reads data/pa_livability.csv. Run from any folder:
    python task2_ols_normal_equation.py
"""
import os

import numpy as np
import matplotlib.pyplot as plt

from common import (FEAT_LABELS, OUT, add_intercept, cv_r2, load, mse, ols, ridge,
                    standardize)

names, types, X_raw, y = load()
n, p = X_raw.shape

# Model:      y = X w + e,   X has a leading column of ones (the intercept)
# Objective:  J(w) = (1/n) ||y - Xw||^2
# Gradient:   dJ/dw = -(2/n) X^T (y - Xw)
# Set to 0:   X^T X w = X^T y            <- normal equation
# Solution:   w* = (X^T X)^(-1) X^T y
# ols() solves the normal equation with np.linalg.lstsq, which avoids forming
# the inverse explicitly and is numerically safer.

Xb = add_intercept(X_raw)
w_ols = ols(Xb, y)
mse_ols = mse(Xb, y, w_ols)
r2 = 1 - mse_ols / np.var(y)

# Inference: standard errors, t-statistics, and variance inflation factors
resid = y - Xb @ w_ols
s2 = resid @ resid / (n - Xb.shape[1])                     # unbiased error variance
se = np.sqrt(np.diag(s2 * np.linalg.inv(Xb.T @ Xb)))
t = w_ols / se
# VIF_j = j-th diagonal of the inverse correlation matrix of the predictors.
# Above ~5 means the predictor is largely explained by the others.
vif = np.diag(np.linalg.inv(np.corrcoef(X_raw, rowvar=False)))
# Standardized coefficients: change in score (in std units) per 1 std change in
# the predictor - comparable across predictors, unlike the raw weights.
beta_std = ols(add_intercept(standardize(X_raw)), standardize(y))[1:]

print("CLOSED-FORM OLS:  w* = (X^T X)^-1 X^T y\n")
print(f"{'Term':<20}{'weight':>10}{'SE':>9}{'t':>8}{'VIF':>7}{'std beta':>10}")
for i, lab in enumerate(["Intercept"] + FEAT_LABELS):
    extra = f"{vif[i-1]:>7.2f}{beta_std[i-1]:>10.3f}" if i else ""
    flag = "   (not significant)" if abs(t[i]) < 2 else ""
    print(f"{lab:<20}{w_ols[i]:>10.4f}{se[i]:>9.4f}{t[i]:>8.2f}{extra}{flag}")

print(f"\nIn-sample:        MSE = {mse_ols:.4f}   R^2 = {r2:.4f}")
r2_cv, mse_cv = cv_r2(Xb, y)
print(f"10-fold CV:       MSE = {mse_cv:.4f}   R^2 = {r2_cv:.4f}   <- honest out-of-sample fit")

# Multicollinearity remedies, compared on cross-validated R^2
print("\nMULTICOLLINEARITY REMEDIES (10-fold CV R^2)")
drop = FEAT_LABELS.index("Home value ($1k)")
X_drop = add_intercept(np.delete(X_raw, drop, axis=1))
print(f"  All 8 predictors (OLS)          {r2_cv:.4f}")
print(f"  Without home value (OLS)        {cv_r2(X_drop, y)[0]:.4f}")

# Ridge works on standardized predictors so the penalty treats them equally.
Xz = add_intercept(standardize(X_raw))
lams = [0.1, 1, 3, 10, 30, 100]
scores = [cv_r2(Xz, y, fit=lambda A, b, lam=lam: ridge(A, b, lam))[0] for lam in lams]
best = int(np.argmax(scores))
print(f"  Ridge, all 8 (best lambda={lams[best]:g})   {scores[best]:.4f}")
w_ridge = ridge(Xz, y, lams[best])[1:]
print(f"\n  {'Predictor':<20}{'OLS std beta':>13}{'Ridge std beta':>16}")
for lab, b_ols, b_r in zip(FEAT_LABELS, beta_std, w_ridge / y.std()):
    print(f"  {lab:<20}{b_ols:>13.3f}{b_r:>16.3f}")

fig, ax = plt.subplots(figsize=(5.5, 5.5))
ax.scatter(y, Xb @ w_ols, s=24, alpha=0.7)
ax.plot([0, 100], [0, 100], "k", lw=1)
ax.set_xlabel("Actual livability score")
ax.set_ylabel("Predicted score (OLS)")
ax.set_title(f"OLS fit, R2 = {r2:.3f} (CV R2 = {r2_cv:.3f})")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "task2_predicted_vs_actual.png"), dpi=150)
plt.close(fig)
print("\nSaved outputs/task2_predicted_vs_actual.png")
