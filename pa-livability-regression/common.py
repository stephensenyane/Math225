"""Shared pieces used by every task script.

Paths, data loading, the least-squares loss and gradient, the closed-form
solution, the iterative optimizers, and cross-validation all live here so the
task scripts only contain the part that is specific to their task.
"""
import os

import numpy as np

# Resolve paths relative to THIS file, so the scripts run from any folder
# (VS Code "Run" button, terminal, etc.) without breaking.
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "pa_livability.csv")
OUT = os.path.join(HERE, "outputs")
os.makedirs(OUT, exist_ok=True)

# CSV columns:
#   0-1   place_name, place_type                       (text)
#   2-9   the 8 predictors (income_k ... owner_pct)    -> X
#   10-13 poverty, uninsured, broadband, rent burden   -> used only to build the score
#   14    livability_score                             -> y
FEAT_LABELS = ["Income ($1k)", "Rent ($100/mo)", "Home value ($1k)", "Unemployment %",
               "Commute (min)", "Bachelor's+ %", "Density (1k/sq mi)", "Owner-occupied %"]
SHORT = ["Inc", "Rent", "HomeV", "Unemp", "Comm", "BA+", "Dens", "Own"]


def load():
    """Return (names, types, X_raw, y): place names, place types, the 8 predictors, the score."""
    names = np.genfromtxt(DATA, delimiter=",", skip_header=1, usecols=0, dtype=str)
    types = np.genfromtxt(DATA, delimiter=",", skip_header=1, usecols=1, dtype=str)
    data = np.genfromtxt(DATA, delimiter=",", skip_header=1)[:, 2:]
    return names, types, data[:, :8], data[:, -1]


def add_intercept(X):
    """Prepend a column of ones so the first weight is the intercept."""
    return np.column_stack([np.ones(len(X)), X])


def standardize(a):
    """z = (a - mean) / std, column by column."""
    return (a - a.mean(axis=0)) / a.std(axis=0)


def mse(X, y, w):
    r = y - X @ w
    return r @ r / len(y)


def grad(X, y, w):
    return (2 / len(y)) * X.T @ (X @ w - y)       # dJ/dw = (2/n) X^T (Xw - y)


def hessian(X):
    return (2 / len(X)) * X.T @ X                 # constant, because J is quadratic


def ols(X, y):
    """Closed-form least squares. lstsq is the numerically stable way to solve
    the normal equation X^T X w = X^T y (no explicit matrix inverse)."""
    return np.linalg.lstsq(X, y, rcond=None)[0]


def ridge(X, y, lam):
    """Ridge regression: minimizes ||y - Xw||^2 + lam * ||w[1:]||^2.
    The intercept (first column) is not penalized."""
    P = lam * np.eye(X.shape[1])
    P[0, 0] = 0.0
    return np.linalg.solve(X.T @ X + P, X.T @ y)


def eigen_range(X):
    """(largest, smallest) eigenvalue of the Hessian."""
    eig = np.linalg.eigvalsh(hessian(X))
    return eig.max(), eig.min()


def iters_to_target(history, target):
    """First iteration whose MSE is <= target, or None if it never gets there."""
    hits = np.flatnonzero(np.asarray(history) <= target)
    return int(hits[0]) if hits.size else None


def optimize(X, y, method, lr=None, max_iter=20000, tol=1e-10):
    """Minimize the MSE with one of: "gd", "newton", "momentum", "adam".

    Momentum:  v <- 0.9 v + g;                    w <- w - lr v
    Adam:      m <- 0.9 m + 0.1 g;  v <- 0.999 v + 0.001 g^2
               w <- w - lr (m / (1-0.9^k)) / (sqrt(v / (1-0.999^k)) + 1e-8)
    Newton:    w <- w - H^-1 g   (exact in one step, because J is quadratic)

    Stops when the relative change in MSE drops below tol, or after max_iter.
    Returns (w, history of MSE values, iterations run).
    """
    w = np.zeros(X.shape[1])
    v = np.zeros(X.shape[1])          # velocity (momentum) / 2nd moment (Adam)
    m = np.zeros(X.shape[1])          # 1st moment (Adam)
    H = hessian(X) if method == "newton" else None
    history = [mse(X, y, w)]
    for k in range(1, max_iter + 1):
        g = grad(X, y, w)
        if method == "gd":
            w = w - lr * g
        elif method == "newton":
            w = w - np.linalg.solve(H, g)
        elif method == "momentum":
            v = 0.9 * v + g
            w = w - lr * v
        elif method == "adam":
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            w = w - lr * (m / (1 - 0.9 ** k)) / (np.sqrt(v / (1 - 0.999 ** k)) + 1e-8)
        else:
            raise ValueError(f"unknown method: {method}")
        history.append(mse(X, y, w))
        if abs(history[-2] - history[-1]) <= tol * max(history[-2], 1e-12):
            break
    return w, np.array(history), k


def cv_r2(X, y, fit=ols, k=10, seed=0):
    """k-fold cross-validated R^2 and MSE: every place is predicted by a model
    that never saw it during fitting."""
    idx = np.random.default_rng(seed).permutation(len(y))
    pred = np.empty(len(y))
    for test in np.array_split(idx, k):
        train = np.setdiff1d(idx, test)
        pred[test] = X[test] @ fit(X[train], y[train])
    cv_mse = np.mean((y - pred) ** 2)
    return 1 - cv_mse / np.var(y), cv_mse

