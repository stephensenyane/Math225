"""Build the livability score (the regression target) and write it into the CSV.

The score is a composite index of four OUTCOME columns that are NOT among the
model's predictors:

    poverty %      (bad  -> sign -1)
    uninsured %    (bad  -> sign -1)
    broadband %    (good -> sign +1)
    rent burden %  (bad  -> sign -1)

Each column is converted to a z-score, multiplied by its sign and weight, and
summed. The sum is then min-max rescaled so the worst place scores 0 and the
best scores 100.

Keeping the predictors out of the score means the regression has to genuinely
predict livability from the predictors. It cannot simply recover the formula
that built its own target.

The script recomputes the score from the component columns every time, so it is
safe to run repeatedly:
    python build_score.py
"""
import csv
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "pa_livability.csv")

# column name -> (sign, weight). Change the weights here to re-balance the index.
COMPONENTS = {
    "poverty_pct":    (-1, 1.0),
    "uninsured_pct":  (-1, 1.0),
    "broadband_pct":  (+1, 1.0),
    "rentburden_pct": (-1, 1.0),
}


def build_score(rows, header):
    total = np.zeros(len(rows))
    for col, (sign, weight) in COMPONENTS.items():
        j = header.index(col)
        x = np.array([float(r[j]) for r in rows])
        total += sign * weight * (x - x.mean()) / x.std()
    return 100 * (total - total.min()) / (total.max() - total.min())


def main():
    with open(DATA, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)

    score_col = header.index("livability_score")
    old = np.array([float(r[score_col]) for r in rows])
    new = build_score(rows, header)
    for r, s in zip(rows, new):
        r[score_col] = f"{s:.4f}"

    with open(DATA, "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)

    print(f"Rebuilt livability_score for {len(rows)} places from: {', '.join(COMPONENTS)}")
    print(f"New score: min {new.min():.2f}, mean {new.mean():.2f}, max {new.max():.2f}")
    print(f"Correlation with the previous score: {np.corrcoef(old, new)[0, 1]:.4f}")


if __name__ == "__main__":
    main()
