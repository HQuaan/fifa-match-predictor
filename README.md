# FIFA International Match Predictor

A time-aware machine-learning predictor for men's international football. It
produces home-win, draw, and away-win probabilities, expected goals, and likely
scorelines without retraining for each prediction.

## Final model

The saved `fifa_predictor.joblib` artifact contains:

- a multiclass logistic-regression result model
- two Poisson-regression expected-goal models
- current team statistics and internal/external Elo ratings
- selected hyperparameters, feature schema, training metadata, and test metrics

The 24 model features include long-term results, internal and external Elo,
neutral-venue status, and rolling statistics from each team's latest 10 completed
matches. A feature row is created before the current result updates team state,
preventing target leakage.

Training uses a chronological split:

```text
Oldest                                              Newest
[ training: 70% ][ validation/tuning: 15% ][ final test: 15% ]
```

The final untouched-test results saved in the artifact are:

| Metric | Result |
|---|---:|
| Accuracy | 58.15% |
| Macro F1 | 0.5237 |
| Draw recall | 27.30% |
| Log loss | 0.8924 |
| Home-goal MAE | 1.0385 |
| Away-goal MAE | 0.8500 |

These are research metrics, not guarantees about future matches.

## Setup

From this directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Predict

Neutral venue:

```bash
python predict.py Argentina France --neutral
```

Normal home/away venue:

```bash
python predict.py Brazil Germany
```

Show saved model details and evaluation metrics:

```bash
python predict.py Argentina France --neutral --show-model-details
```

List or search valid team names:

```bash
python predict.py --list-teams
python predict.py --list-teams --filter vietnam
```

Control the number of displayed scorelines:

```bash
python predict.py Argentina France --neutral --top-scores 10
```

Misspelled team names produce suggestions and a non-zero command exit status.

## Retrain

```bash
python train_model.py
```

Training downloads the public match dataset through KaggleHub, loads external
ratings from `cleaned_elo.csv`, tunes Elo settings, draw weighting, and the
logistic/Poisson outcome blend using validation data, evaluates once on the
newest test data, then atomically replaces `fifa_predictor.joblib`.

Refresh `cleaned_elo.csv` from its source dataset when necessary:

```bash
python elo.py
```

## Test

```bash
python -m unittest -v
```

Tests verify feature-schema compatibility, normalized probabilities, neutral
venue symmetry, scoreline normalization, team validation, and CLI failures.

## Project files

- `train_model.py` — feature engineering, tuning, evaluation, and training
- `predict.py` — prediction library and command-line interface
- `test_predict.py` — automated regression tests
- `elo.py` — external Elo data preparation
- `cleaned_elo.csv` — prepared external pre-match Elo ratings
- `fifa_predictor.joblib` — ready-to-use trained artifact
