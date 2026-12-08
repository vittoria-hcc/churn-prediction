# Churn prediction: music-streaming logs (Kaggle class challenge)

We predict which users of a music-streaming service cancel their subscription in the 10 days after
20 November 2018. Our final model reaches a cross-validated balanced accuracy of **0.695** and a public
leaderboard score of **0.685** (first submission: 0.577).

The full story, with the reasoning behind every change, is in [`report/report.pdf`](report/report.pdf).
Every submission and its score is in [`LEADERBOARD.md`](LEADERBOARD.md).

## Final pipeline (`churn_snapshot34.ipynb`)

1. **34 daily snapshots** (8 Oct to 10 Nov, 514,037 user × date rows): features from events before each
   cutoff, target = cancellation in the next 10 days, already-cancelled users removed.
2. **246 features** in 5 families: window counts, per-song ratios, session behaviour, page recency, trends.
   They focus on the four pages that precede every cancellation (Downgrade, Roll Advert, Settings, Thumbs Down).
3. **Validation**: 5 user folds × 3 validation dates. Training only uses cutoffs at least 10 days before the
   validation date. A leakage audit compares features built from full and truncated logs.
4. **Model**: strongly regularised LightGBM (7 leaves, ≥ 500 rows per leaf, 0.01 × 800 rounds), averaged over 5 seeds.
5. **Threshold**: the mean predicted probability on the test set (flags about 35% of users).

## Repository structure

Notebooks are listed in the order we worked on them. Each one answers a question raised by the previous one.

| Notebook | Question | Public LB |
| --- | --- | --- |
| `churnproject.ipynb` | Data cleaning, exploration, first snapshot design | – |
| `churn_baseline.ipynb` | Does a simple CatBoost baseline work? | 0.577 |
| `churn_sliding_models.ipynb` (+ `.py`) | Sliding snapshots with logistic regression, random forest and gradient boosting | 0.566 – 0.611 |
| `churn_prediction_1.ipynb`, `churn_prediction_daily.ipynb` | Do daily snapshots beat 10-day spacing? | 0.628 |
| `churn_experiments_cells.ipynb` | Snapshot spacing, tuning, LightGBM / XGBoost, blending | 0.591 – 0.612 |
| `churn_feature_study.ipynb` | Do extra feature groups help? (single tuning split) | 0.573 – 0.628 |
| `churn_cv_selection.ipynb` | Metric check, 5-fold user CV, feature selection, threshold for balanced accuracy | 0.631 – 0.636 |
| `churn_sequence_nn.ipynb` | Do neural networks on daily sequences help? (negative result, not submitted) | – |
| `churn_snapshot34.ipynb` | **Final**: 34 snapshots, behavioural features, regularised LightGBM, ablation | **0.685** |

Result folders (`*_results/`, `*_output/`) hold the small outputs of each notebook: CSV summaries, figures and
submission files. Large caches (`*.parquet`, `*.joblib`) are not versioned; the notebooks rebuild them.

`partner_kit/` contains the feature engineering of the final model as a standalone module (`churn_features.py`) and a template notebook that evaluates any new model with the same validation (`new_model_template.ipynb`).

`report/` contains the LaTeX source of the report, its figures and `make_figures.py` (run from the repository root).

## How to run

```bash
pip install -r requirements.txt
```

Put `train.parquet`, `test.parquet` and `example_submission.csv` from Kaggle in the repository root. They are
not versioned because of their size. Then run `churn_snapshot34.ipynb` from top to bottom (about 40 minutes on
a laptop). It needs `churn_cv_selection_results/user_folds.csv` and `chosen_features.json` (included) for the
fold assignment and the comparison with the previous pipeline. That comparison also uses the feature cache of
`churn_feature_study.ipynb`, so run that notebook first if you want to reproduce it.

To try another model on the same features without the earlier notebooks, use `partner_kit/` (see above).

## Main findings

- The leaderboard metric is balanced accuracy, not F1. Moving the threshold alone took validation from 0.600 to 0.663.
- A tuning split with about 112 churners was too small: feature "improvements" chosen on it did not survive.
- Features explain most of the final gain (per-song ratios: +0.014). Equal weighting per user hurt (−0.010).
  The choice between gradient-boosting libraries, blends or neural networks changed scores by less than 0.005.

## Acknowledgement

The analysis of the pages that precede cancellations and the regularised LightGBM recipe were suggested by
another team's report in the same challenge. We re-implemented and tested every element ourselves.
