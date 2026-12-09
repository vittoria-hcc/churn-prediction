# %% [markdown]
# # Churn prediction: sliding windows and three models
# A row represents ONE USER at ONE PREDICTION DATE, not one event.
# X uses only events before the cutoff; y uses cancellation in [cutoff, cutoff+10d).
# Assumptions: observations are complete to Nov 20; test predicts Nov 20–30.
# The competition metric is unknown. F1 is a PROVISIONAL selection criterion.
# Binary submissions alone do not establish that Kaggle uses F1.
# Original datasets and the original notebook are never modified.

# %%
from pathlib import Path
import gc
import json
import warnings
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib.pyplot as plt
import joblib
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (roc_auc_score, average_precision_score, log_loss,
    precision_recall_curve, precision_score, recall_score, f1_score,
    accuracy_score, ConfusionMatrixDisplay)
from threadpoolctl import threadpool_limits

DATA_DIR = Path('/Users/vittoria/Desktop/X courses/semester 1/Python for Datascience/churn-prediction-26-27 (1)')
OUTPUT_DIR = Path.cwd() / 'sliding_churn_results'
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
SEED = 42
HORIZON_DAYS = 10
STEP_DAYS = 10  # Set to 1 for daily sliding snapshots: slower and more correlated.
FIRST_CUTOFF = pd.Timestamp('2018-10-21')
OBSERVATION_END = pd.Timestamp('2018-11-20')
EVALUATION_CUTOFF = OBSERVATION_END - pd.Timedelta(days=HORIZON_DAYS)
TEST_CUTOFF = pd.Timestamp('2018-11-20')  # Confirm against the competition rules.
CUTOFFS = pd.date_range(FIRST_CUTOFF, EVALUATION_CUTOFF, freq=f'{STEP_DAYS}D')
# Always include the final eligible cutoff even if a different step misses it.
CUTOFFS = CUTOFFS.union(pd.DatetimeIndex([EVALUATION_CUTOFF]))
PAGES = ['NextSong', 'Thumbs Up', 'Thumbs Down', 'Add to Playlist', 'Add Friend',
         'Roll Advert', 'Error', 'Help', 'Downgrade', 'Submit Downgrade',
         'Upgrade', 'Submit Upgrade', 'Home', 'Settings', 'Save Settings', 'Logout', 'About']
COLUMNS = ['userId', 'time', 'page', 'sessionId', 'registration', 'level',
           'length', 'artist', 'song']

# %% [markdown]
# ## Why these models?
# 1. Logistic regression: a regularized, interpretable linear baseline. Scaling
#    matters; it cannot automatically learn complex feature interactions.
# 2. Random forest: averages many randomized trees. It captures nonlinearities
#    and interactions. Limited depth and minimum leaf size control memorization.
# 3. Histogram gradient boosting: sequential trees correct earlier errors. It is
#    efficient on numerical tables and handles missing numerical values directly.
#    Small trees and L2 regularization reduce overfitting.
# None is assumed to be the winner. We choose on tuning users, then report a
# separate evaluation. No CatBoost, neural networks, or per-user models are used.
# Documentation:
# https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
# https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html
# https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html

# %%
def load_events(path):
    # Read only useful columns. Dictionary encoding saves memory on repeated text.
    data = pq.read_table(path, columns=COLUMNS,
        read_dictionary=['userId', 'page', 'level', 'artist', 'song']).to_pandas()
    if data.userId.isna().any() or data.time.isna().any():
        raise ValueError('Missing IDs/timestamps must be investigated.')
    return data


def first_cancellations(events):
    return (events.loc[events.page.eq('Cancellation Confirmation')]
            .groupby('userId', observed=True).time.min())


def safe_rate(numerator, denominator):
    # Undefined is different from an observed zero. Pipelines handle missingness.
    return numerator / denominator.replace(0, np.nan)


def make_features(events, cutoff, user_ids):
    cutoff = pd.Timestamp(cutoff)
    ids = pd.Index(user_ids, dtype='object', name='userId').astype(str)
    # This boundary is applied BEFORE any feature calculation.
    history = events.loc[events.time.lt(cutoff)]
    if history.empty:
        raise ValueError('No observable history at cutoff.')
    coverage_start = history.time.min().floor('D')
    # Exclude cancellation pages and test-only login/registration pages.
    h = history.loc[history.userId.isin(ids) & history.page.isin(PAGES)].copy()
    h['day'] = h.time.dt.floor('D')
    g = h.groupby('userId', observed=True)
    x = pd.DataFrame(index=ids)
    reg = g.registration.min().reindex(ids)
    x['account_age_days'] = (cutoff - reg).dt.total_seconds() / 86400
    x['observed_days_capped_14'] = ((cutoff - reg.clip(lower=coverage_start))
                                   .dt.total_seconds() / 86400).clip(0, 14)
    x['has_full_14d_history'] = x.observed_days_capped_14.ge(14).astype(int)
    last = g.time.max().reindex(ids)
    x['days_since_last_activity'] = (cutoff-last).dt.total_seconds()/86400
    last_song = h.loc[h.page.eq('NextSong')].groupby('userId', observed=True).time.max()
    x['days_since_last_song'] = (cutoff-last_song.reindex(ids)).dt.total_seconds()/86400
    x['has_song_history'] = x.days_since_last_song.notna().astype(int)
    latest = h.loc[g.time.idxmax(), ['userId', 'level']].set_index('userId').level
    latest = latest.astype(object).reindex(ids)
    x['is_paid'] = latest.map({'paid': 1, 'free': 0})
    x['subscription_unknown'] = latest.isna().astype(int)

    def aggregate_window(start, end, suffix):
        w = h.loc[h.time.ge(start) & h.time.lt(end)]
        wg = w.groupby('userId', observed=True)
        z = pd.DataFrame(index=ids)
        z['events'] = wg.size().reindex(ids, fill_value=0)
        z['sessions'] = wg.sessionId.nunique().reindex(ids, fill_value=0)
        z['active_days'] = wg.day.nunique().reindex(ids, fill_value=0)
        counts = w.groupby(['userId', 'page'], observed=True).size().unstack(fill_value=0)
        counts = counts.reindex(index=ids, columns=PAGES, fill_value=0)
        for page in PAGES:
            name = 'songs' if page == 'NextSong' else page.lower().replace(' ', '_')
            z[name] = counts[page]
        z['songs_per_session'] = safe_rate(z.songs, z.sessions)
        z['songs_per_active_day'] = safe_rate(z.songs, z.active_days)
        for page in ['thumbs_up', 'thumbs_down', 'roll_advert', 'add_to_playlist', 'add_friend']:
            z[f'{page}_per_song'] = safe_rate(z[page], z.songs)
        z['error_rate'] = safe_rate(z.error, z.events)
        songs = w.loc[w.page.eq('NextSong')]
        sg = songs.groupby('userId', observed=True)
        for col in ['artist', 'song']:
            z[f'unique_{col}s'] = sg[col].nunique().reindex(ids, fill_value=0)
        z['artist_diversity'] = safe_rate(z.unique_artists, z.songs)
        # Song duration is duration of songs STARTED, not verified listening time.
        z['song_duration_hours'] = sg.length.sum().reindex(ids, fill_value=0)/3600
        sessions = w.groupby(['userId', 'sessionId'], observed=True).agg(
            first=('time', 'min'), last=('time', 'max'))
        duration = (sessions['last']-sessions['first']).dt.total_seconds()/60
        z['median_observed_session_minutes'] = duration.groupby(level=0).median().reindex(ids)
        # Sessions crossing window boundaries are clipped; one-event sessions = 0.
        weekend = songs.loc[songs.time.dt.dayofweek.ge(5)].groupby('userId', observed=True).size()
        z['weekend_song_share'] = safe_rate(weekend.reindex(ids, fill_value=0), z.songs)
        return z.add_suffix('_' + suffix)

    recent = aggregate_window(cutoff-pd.Timedelta(days=7), cutoff, 'recent_7d')
    previous = aggregate_window(cutoff-pd.Timedelta(days=14), cutoff-pd.Timedelta(days=7), 'previous_7d')
    short = aggregate_window(cutoff-pd.Timedelta(days=3), cutoff, 'recent_3d')
    x = pd.concat([x, recent, previous, short], axis=1)
    # Absolute changes preserve direction; smoothed ratios express relative size.
    for name in ['songs', 'sessions', 'active_days', 'events', 'add_to_playlist',
                 'thumbs_down', 'error', 'help', 'downgrade', 'submit_downgrade']:
        a, b = x[name+'_recent_7d'], x[name+'_previous_7d']
        x[name+'_change'] = a-b
        x[name+'_ratio'] = (a+1)/(b+1)
    # Difference of rates, not a ratio of ratios. Undefined rates stay missing.
    for name in ['songs_per_session', 'thumbs_down_per_song', 'thumbs_up_per_song',
                 'roll_advert_per_song', 'add_to_playlist_per_song', 'error_rate',
                 'median_observed_session_minutes']:
        x[name+'_change'] = x[name+'_recent_7d']-x[name+'_previous_7d']

    # Include the last level BEFORE the recent window when detecting transitions.
    # Using only recent rows would miss a transition on the first recent event.
    levels = h.loc[h.level.notna(), ['userId', 'time', 'level']].sort_values(
        ['userId', 'time'], kind='stable')
    prev_level = levels.groupby('userId', observed=True)['level'].shift()
    is_recent = levels.time.ge(cutoff-pd.Timedelta(days=7))
    for name, old, new in [('paid_to_free_7d', 'paid', 'free'), ('free_to_paid_7d', 'free', 'paid')]:
        changed = levels.loc[is_recent & prev_level.eq(old) & levels.level.eq(new)]
        x[name] = x.index.isin(changed.userId).astype(int)
    # IDs, dates, names and the target are deliberately absent from X.
    x = x.astype('float32')
    assert x.index.is_unique and not np.isinf(x.to_numpy()).any()
    return x


def make_snapshot(events, cutoff):
    cutoff = pd.Timestamp(cutoff)
    end = cutoff + pd.Timedelta(days=HORIZON_DAYS)
    if end > OBSERVATION_END:
        raise ValueError('Incomplete future window: cannot assign reliable labels.')
    cancelled = first_cancellations(events)
    seen = set(events.loc[events.time.lt(cutoff), 'userId'].astype(str))
    past_churn = set(cancelled.loc[cancelled.lt(cutoff)].index.astype(str))
    ids = sorted(seen-past_churn)
    x = make_features(events, cutoff, ids)
    when = cancelled.reindex(x.index)
    x['target'] = (when.ge(cutoff) & when.lt(end)).astype('int8')
    x['cutoff'] = cutoff
    return x.reset_index()

# %% [markdown]
# ## Create the sliding snapshots
# Default: Oct 21, Oct 31, Nov 10. Outcome windows do not overlap at a 10-day
# step. Daily snapshots are allowed but correlated; a cancellation can label
# several rows positive. Never randomly split snapshot rows across sets.

# %%
train_events = load_events(DATA_DIR/'train.parquet')
print('Training events:', len(train_events), 'users:', train_events.userId.nunique())
all_user_ids = np.sort(train_events.userId.astype(str).unique())
# Split identities BEFORE constructing model datasets. No user's snapshots cross
# between fitting, threshold tuning and final local evaluation.
fit_users, heldout = train_test_split(all_user_ids, test_size=0.4, random_state=SEED)
tune_users, eval_users = train_test_split(heldout, test_size=0.5, random_state=SEED)
assert not (set(fit_users)&set(tune_users) or set(fit_users)&set(eval_users) or set(tune_users)&set(eval_users))
split_map = pd.Series('fit', index=all_user_ids)
split_map.loc[tune_users] = 'tune'
split_map.loc[eval_users] = 'evaluation'
split_map.rename_axis('userId').rename('split').to_csv(OUTPUT_DIR/'user_split.csv')

snapshots = []
for cutoff in CUTOFFS:
    print('Building snapshot:', cutoff.date(), flush=True)
    snapshots.append(make_snapshot(train_events, cutoff))
table = pd.concat(snapshots, ignore_index=True)
assert not table.duplicated(['userId', 'cutoff']).any()
feature_cols = table.columns.difference(['userId', 'cutoff', 'target']).tolist()
print(table.groupby('cutoff').target.agg(['size', 'sum', 'mean']))
table.to_parquet(OUTPUT_DIR/'design_matrix.parquet', index=False)

# A direct audit: removing future rows must not alter any feature.
audit_ids = table.loc[table.cutoff.eq(EVALUATION_CUTOFF), 'userId'].head(10).tolist()
audit = train_events.loc[train_events.userId.isin(audit_ids)]
pd.testing.assert_frame_equal(
    make_features(audit, EVALUATION_CUTOFF, audit_ids),
    make_features(audit.loc[audit.time.lt(EVALUATION_CUTOFF)], EVALUATION_CUTOFF, audit_ids))
del train_events, audit, snapshots
gc.collect()

# %% [markdown]
# ## Strict comparison: different users AND later prediction date
# Fit: Group A at cutoffs whose 10-day labels finish by Nov 10 (Oct 21, Oct 31).
# Tune: Group B at Nov 10. Choose thresholds and the provisional winning model.
# Evaluate: Group C at Nov 10. Thresholds and model choice are already locked.
# Evaluation scores become tuning scores if repeatedly used to redesign models.
# Final refit later uses all users and all fully labelled cutoffs, including Nov 10.

# %%
fit = table.loc[table.userId.isin(fit_users) &
    (table.cutoff + pd.Timedelta(days=HORIZON_DAYS)).le(EVALUATION_CUTOFF)].copy()
tune = table.loc[table.userId.isin(tune_users) & table.cutoff.eq(EVALUATION_CUTOFF)].copy()
evaluation = table.loc[table.userId.isin(eval_users) & table.cutoff.eq(EVALUATION_CUTOFF)].copy()
for name, frame in [('fit', fit), ('tune', tune), ('evaluation', evaluation)]:
    assert not frame.empty and frame.target.nunique() == 2
    print(name, 'rows:', len(frame), 'users:', frame.userId.nunique(), 'churn:', frame.target.mean())

# Equal total weight per user prevents long-observed users dominating simply
# because they contribute more snapshots. This does not make rows independent.
def user_weights(frame):
    w = 1/frame.groupby('userId').userId.transform('size')
    return (w/w.mean()).to_numpy()

models = {
    'logistic_regression': make_pipeline(
        SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=True),
        StandardScaler(), LogisticRegression(C=0.1, max_iter=3000, random_state=SEED)),
    'random_forest': make_pipeline(
        SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=True),
        RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=15,
            max_features='sqrt', n_jobs=4, random_state=SEED)),
    'hist_gradient_boosting': make_pipeline(
        HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
            max_leaf_nodes=15, min_samples_leaf=30, l2_regularization=5,
            early_stopping=False, random_state=SEED)),
}
# Fixed iterations avoid automatic random-row early-stopping splits between
# correlated snapshots. Tune iterations later using the explicit tuning users.
# No automatic class weighting: it can distort probabilities. We first address
# imbalance through appropriate metrics and threshold selection.


def fit_model(model, frame):
    estimator_name = model.steps[-1][0]
    with threadpool_limits(limits=4):
        model.fit(frame[feature_cols], frame.target,
                  **{estimator_name+'__sample_weight': user_weights(frame)})
    return model


def choose_threshold(y, p):
    precision, recall, thresholds = precision_recall_curve(y, p)
    f1 = 2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1], 1e-12)
    return float(thresholds[np.argmax(f1)])


def scores(y, p, threshold):
    binary = p >= threshold
    return dict(roc_auc=roc_auc_score(y, p), average_precision=average_precision_score(y, p),
        log_loss=log_loss(y, p), precision=precision_score(y, binary, zero_division=0),
        recall=recall_score(y, binary, zero_division=0), f1=f1_score(y, binary, zero_division=0),
        accuracy=accuracy_score(y, binary), predicted_churn_rate=binary.mean())

# %%
thresholds, fitted, tuning_rows = {}, {}, []
for name, prototype in models.items():
    print('Training:', name, flush=True)
    model = fit_model(clone(prototype), fit)
    with threadpool_limits(limits=4):
        p = model.predict_proba(tune[feature_cols])[:, 1]
    thresholds[name] = choose_threshold(tune.target, p)
    fitted[name] = model
    tuning_rows.append(dict(model=name, threshold=thresholds[name], **scores(tune.target, p, thresholds[name])))
tuning_results = pd.DataFrame(tuning_rows).set_index('model')
# Provisional winner is locked BEFORE inspecting evaluation results.
winner = tuning_results.f1.idxmax()
print('Tuning results:\n', tuning_results.round(4))
print('Provisional F1 winner:', winner)
tuning_results.to_csv(OUTPUT_DIR/'tuning_results.csv')

# %%
evaluation_rows = []
fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
for ax, (name, model) in zip(axes, fitted.items()):
    with threadpool_limits(limits=4):
        p = model.predict_proba(evaluation[feature_cols])[:, 1]
    evaluation_rows.append(dict(model=name, threshold=thresholds[name],
                               **scores(evaluation.target, p, thresholds[name])))
    ConfusionMatrixDisplay.from_predictions(evaluation.target, p >= thresholds[name],
        display_labels=['No churn', 'Churn'], ax=ax, colorbar=False)
    ax.set_title(name.replace('_', ' '))
    pd.DataFrame({'userId': evaluation.userId, 'actual': evaluation.target,
                  'probability': p, 'predicted': (p >= thresholds[name]).astype(int)}
                 ).to_csv(OUTPUT_DIR/f'evaluation_predictions_{name}.csv', index=False)
plt.tight_layout()
plt.savefig(OUTPUT_DIR/'confusion_matrices.png', dpi=160)
plt.show()
evaluation_results = pd.DataFrame(evaluation_rows).set_index('model')
evaluation_results.to_csv(OUTPUT_DIR/'evaluation_results.csv')
print('Separate evaluation results:\n', evaluation_results.round(4))
print('Always-zero accuracy:', 1-evaluation.target.mean(), '; always-zero F1: 0')
print('Constant-probability log loss:', log_loss(evaluation.target,
    np.full(len(evaluation), fit.target.mean())))

# %% [markdown]
# ## Refit and create three BINARY submissions
# Thresholds remain fixed from tuning. Refit preprocessing and each model on ALL
# eligible labelled snapshots. Test IDs/order come from the example submission;
# its target values are placeholders and must never be treated as true labels.
# The chosen threshold may shift after refitting or over time: this is a limit
# of the baseline, not a reason to use the hidden test outcomes.

# %%
sample = pd.read_csv(DATA_DIR/'example_submission.csv', dtype={'id': str})
test_events = load_events(DATA_DIR/'test.parquet')
assert sample.id.is_unique and set(sample.id) == set(test_events.userId.astype(str))
assert not set(sample.id)&set(all_user_ids)
X_test = make_features(test_events, TEST_CUTOFF, sample.id.tolist())[feature_cols]
assert X_test.index.tolist() == sample.id.tolist()
X_test.to_parquet(OUTPUT_DIR/'test_features.parquet')
del test_events
gc.collect()
for name, prototype in models.items():
    print('Final refit:', name, flush=True)
    final_model = fit_model(clone(prototype), table)
    with threadpool_limits(limits=4):
        probability = final_model.predict_proba(X_test)[:, 1]
    assert np.isfinite(probability).all()
    submission = sample[['id']].copy()
    submission['target'] = (probability >= thresholds[name]).astype('int8')
    assert submission.shape == sample.shape and set(submission.target) <= {0, 1}
    assert not submission.isna().any().any()
    submission.to_csv(OUTPUT_DIR/f'submission_{name}.csv', index=False)
    joblib.dump(final_model, OUTPUT_DIR/f'{name}.joblib')
    if name == winner:
        submission.to_csv(OUTPUT_DIR/'submission_selected.csv', index=False)
metadata = dict(selected_model=winner, selection_metric='F1 (provisional; Kaggle metric unknown)',
    thresholds=thresholds, feature_columns=feature_cols, step_days=STEP_DAYS,
    cutoffs=[str(t.date()) for t in CUTOFFS], test_cutoff=str(TEST_CUTOFF.date()),
    training_rows=len(table), feature_count=len(feature_cols), submission_rows=len(sample))
(OUTPUT_DIR/'run_metadata.json').write_text(json.dumps(metadata, indent=2))
print('Saved models, results and binary submissions to:', OUTPUT_DIR.resolve())

# %% [markdown]
# ## Interpretation and next experiments
# - Compare against always-zero predictions: accuracy alone is misleading.
# - Read precision/recall together: lower thresholds catch more churners but
#   produce more false positives. F1 is only provisional until the metric is known.
# - This is a fixed baseline comparison, not exhaustive hyperparameter tuning.
# - Changes and raw weekly counts are deliberately both present. Some features
#   are redundant; compare feature groups by ablation on tuning users.
# - Compare STEP_DAYS=10 versus 5 versus 1 on the SAME held-out users. More rows
#   do not mean more independent evidence. Do not select by evaluation repeatedly.
# - Feature history overlaps between snapshots; each cutoff is still past-only.
# - Song duration and observed session span are proxies, not actual listening time.
# - New accounts have shorter histories; retain the full-history flag.
# - A predictive association is not a causal explanation for cancellation.
# - Confirm the test cutoff and Kaggle metric before interpreting a leaderboard score.
