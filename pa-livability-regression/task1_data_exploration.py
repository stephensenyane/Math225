"""Task 1 - Data exploration: summary statistics, correlation matrix, and a
livability ranking of every place.

Reads data/pa_livability.csv. Run from any folder:
    python task1_data_exploration.py
"""
import os

import numpy as np
import matplotlib.pyplot as plt

from common import FEAT_LABELS, OUT, SHORT, load

names, types, X_raw, y = load()
n, p = X_raw.shape

print(f"Data set: {n} Pennsylvania cities/boroughs, {p} predictors + livability score\n")

all_vars = np.column_stack([X_raw, y])
all_labels = FEAT_LABELS + ["Livability score"]
short = SHORT + ["Score"]

# Summary statistics
print("SUMMARY STATISTICS")
print(f"{'Variable':<20}{'Mean':>10}{'Std':>10}{'Min':>10}{'Median':>10}{'Max':>10}")
for j, lab in enumerate(all_labels):
    c = all_vars[:, j]
    print(f"{lab:<20}{c.mean():>10.2f}{c.std():>10.2f}{c.min():>10.2f}"
          f"{np.median(c):>10.2f}{c.max():>10.2f}")

# Correlation matrix
R = np.corrcoef(all_vars, rowvar=False)
print("\nCORRELATION MATRIX")
print(" " * 8 + "".join(f"{s:>8}" for s in short))
for i, s in enumerate(short):
    print(f"{s:<8}" + "".join(f"{R[i, j]:>8.2f}" for j in range(len(short))))

# Heatmap
fig, ax = plt.subplots(figsize=(8.5, 7))
im = ax.imshow(R, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(all_labels)), all_labels, rotation=45, ha="right")
ax.set_yticks(range(len(all_labels)), all_labels)
for i in range(len(all_labels)):
    for j in range(len(all_labels)):
        ax.text(j, i, f"{R[i, j]:.2f}", ha="center", va="center", fontsize=8)
fig.colorbar(im, ax=ax, label="Pearson r")
ax.set_title("Correlation matrix")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "task1_correlation_matrix.png"), dpi=150)
plt.close(fig)

# Rank every place by livability score
order = np.argsort(-y)          # highest score first
print("\n" + "=" * 46)
print("LIVABILITY RANKING (all places, high to low)")
print("=" * 46)
print(f"{'Rank':>4}  {'Score':>6}  {'Place':<28}{'Type'}")
for rank, i in enumerate(order, start=1):
    print(f"{rank:>4}  {y[i]:>6.1f}  {names[i]:<28}{types[i]}")

# Save the ranked table to its own CSV so it can be opened in Excel
with open(os.path.join(OUT, "livability_ranking.csv"), "w") as out:
    out.write("rank,place_name,place_type,livability_score\n")
    for rank, i in enumerate(order, start=1):
        out.write(f"{rank},{names[i]},{types[i]},{y[i]:.2f}\n")

print("\nSaved outputs/task1_correlation_matrix.png and outputs/livability_ranking.csv")
