# XGBoost Research Reproduction

A simple, beginner-friendly reproduction of **XGBoost: A Scalable Tree Boosting System** (Tianqi Chen & Carlos Guestrin, KDD 2016) using the HIGGS physics dataset and four standalone Jupyter notebooks.

No config files or command-line flags — every notebook has a plain Python `SETTINGS` cell at the top that you can edit directly.

## Quick Start

1. **Install packages:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Add the dataset:** download the 11M-row **HIGGS dataset** from the UCI Machine Learning Repository and place it at:
   ```text
   data/raw/HIGGS.csv.gz
   ```
3. **Run the notebooks in order:** open Jupyter (`jupyter lab` or `jupyter notebook`) and run each file inside `notebooks/`.

## Workflow

| File | What it does |
|---|---|
| `notebooks/helpers.py` | Shared utilities for loading HIGGS, stratified splits, peak RAM tracking, evaluation, and saving outputs |
| `notebooks/01_eda_higgs.ipynb` | Exploratory data analysis: data quality, class balance, mass/feature distributions, and correlations |
| `notebooks/02_xgboost_and_split_methods.ipynb` | XGBoost scaling (10k–500k rows) and Exact vs. Histogram split comparison at 500k rows |
| `notebooks/03_model_comparison.ipynb` | Head-to-head comparison of Decision Tree, Random Forest, XGBoost, and LightGBM on the same 500k split |
| `notebooks/04_hyperparameter_study.ipynb` | One-at-a-time sweep across 7 XGBoost hyperparameters, base vs. tuned check, and gain feature importances (100k rows) |

All generated CSV tables are saved to `results/tables/` and charts to `results/plots/`.

## Report & Notes

- **[Final Research Report](reports/final_report.md)** — full findings, tables, comparisons, and limitations
- **[docs/paper_summary.md](docs/paper_summary.md)** — plain-English summary of the 2016 paper
- **[docs/paper_notes.md](docs/paper_notes.md)** — quick study notes and glossary
- **[docs/xgboost_algorithm.md](docs/xgboost_algorithm.md)** — step-by-step algorithm walkthrough and example
- **[docs/mathematical_derivations.md](docs/mathematical_derivations.md)** — objective, leaf weight, and split gain math
- **[docs/hyperparameter_analysis.md](docs/hyperparameter_analysis.md)** — guide to each tuned XGBoost parameter

## License

This project is licensed under the [MIT License](LICENSE).
