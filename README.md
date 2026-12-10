# Churn prediction

We predict which users of a music-streaming service will cancel in the 10 days after 20 November 2018.
The score is balanced accuracy.

| Notebook | What it does |
|---|---|
| `1_exploration_cleaning` | look at the logs, clean them, see what users do before leaving |
| `2_features_79` | first features: simple counts and averages (our score 0.671) |
| `3_features_246` | features built around the pages seen before a cancellation (0.694) |
| `4_features_302` | the same pages, split by free and paid users (0.698) |
| `5_models` | compare the feature sets and seven models |
| `6_final_model` | try Optuna, train the final model, write the predictions |

**Results:** `submission.csv` (0 or 1 for each user) and `probabilities.csv`. The report is in `report/`.

**To run:** install `requirements.txt`, put `train.parquet`, `test.parquet` and `example_submission.csv`
from Kaggle in a folder named `data/`, then run notebooks 1 to 6 in order.
Notebooks 5 and 6 take about 30 to 45 minutes each.

Our first experiments are in the commit history.
