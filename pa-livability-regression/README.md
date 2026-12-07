# Pennsylvania City & Borough Livability — OLS & Optimization

Predicting a **livability score** for 249 Pennsylvania cities and boroughs with
ordinary least squares (OLS), and solving the same regression five different
ways to compare optimization methods.

Built with NumPy and Matplotlib only. Data comes from the U.S. Census Bureau's
2020–2024 ACS 5-Year Data Profile.

## Project structure

```
pa-livability-regression/
├── data/
│   └── pa_livability.csv          # the cleaned dataset (see below)
├── common.py                      # shared loading, loss, gradient, optimizers, CV
├── build_score.py                 # builds livability_score from the outcome columns
├── task1_data_exploration.py      # summary stats, correlation matrix, ranking
├── task2_ols_normal_equation.py   # closed-form OLS + standard errors, VIF, CV, ridge
├── task3_gradient_descent.py      # gradient descent
├── task4_newton_method.py         # Newton's method
├── task5_adaptive_optimizers.py   # Momentum & Adam vs gradient descent
├── task6_standardization.py       # standardization study
├── task7_performance_comparison.py# table + bar chart of all methods
├── toy_verification.py            # checks every method on synthetic data
├── correlation_matrix_pure.py     # correlation matrix without NumPy (bonus)
├── reports/                       # main report + code report (Word)
├── outputs/                       # created on run: figures + ranking CSV
├── requirements.txt
└── README.md
```

## How to run

### 1. Install the two libraries
```bash
pip install -r requirements.txt
```

### 2. Run any task
Each script is standalone and finds the data on its own, so you can run it from
anywhere:
```bash
python task1_data_exploration.py
python task3_gradient_descent.py
```
In **VS Code**, open a task file and press the ▶ Run button. Each script prints
its results to the terminal and saves its figure(s) into `outputs/`. Figures are
saved, not shown in pop-up windows, so the scripts never block.

## The dataset (`data/pa_livability.csv`)

One row per place. Columns:

| Columns | Meaning |
|---|---|
| `place_name`, `place_type` | the city/borough name and type |
| `income_k … owner_pct` (8 cols) | the **predictors** (model inputs, X) |
| `poverty_pct … rentburden_pct` (4 cols) | the outcome columns that build the score |
| `livability_score` | the **target** (y), 0–100 |

### How the livability score is built
The ACS data has no ready-made score, so `build_score.py` builds one as a
composite index of four outcome columns: poverty % (−), uninsured % (−),
broadband % (+) and rent burden % (−). Each column is converted to a z-score,
multiplied by its sign and weight (equal weights by default, editable in
`COMPONENTS`), summed, then rescaled so the worst place scores 0 and the best
100.

**None of these four columns is a predictor.** The regression therefore has to
genuinely predict livability from income, housing, jobs, commute, education,
density and ownership. It cannot recover the formula that built its own target.
(An earlier version also put income, unemployment, commute and bachelor's+
inside the score, which inflated R² to 0.84.) Rerun `python build_score.py`
after changing the weights.

## Results

### The model (task 2)

| | MSE | R² |
|---|---|---|
| In-sample | 97.19 | 0.611 |
| **10-fold cross-validated** | 109.56 | **0.561** |

The cross-validated figure is the honest one: each place is predicted by a model
that never saw it.

Significant predictors (|t| > 2): income (+), rent (−), unemployment (−) and
commute (−). Home value, bachelor's+, density and owner-occupied are not
significant once the others are in the model. Income and home value overlap
heavily (r = 0.80; VIF 6.2 and 5.5), so read their individual weights with
caution. Dropping home value or using ridge regression gives the same
out-of-sample fit (CV R² ≈ 0.565).

### Optimizers (task 7)

| Method | Final MSE | Iterations to within 1% of OLS |
|---|---|---|
| Closed-form OLS | 97.19 | direct |
| Gradient descent (raw) | 111.68 | did not converge (20,000 run) |
| Newton (raw) | 97.19 | 1 |
| Momentum (raw) | 110.71 | did not converge (20,000 run) |
| Adam (raw) | 97.19 | 2,683 |
| Gradient descent (standardized) | 97.19 | 38 |
| Newton (standardized) | 97.19 | 1 |
| Momentum (standardized) | 97.19 | 36 |
| Adam (standardized) | 97.19 | 48 |

"Iterations to within 1%" is the first iteration whose MSE is within 1% of the
OLS optimum. The runs continue a little longer until the MSE stops changing.

**Takeaway:** Newton solves a quadratic problem in one step. On raw data the
problem is badly conditioned (condition number ≈ 3.5 million), so plain gradient
descent and Momentum stall. Standardizing the variables drops the condition
number to ≈ 33 and makes every iterative method converge in under 50 iterations.
