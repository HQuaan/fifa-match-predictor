from pathlib import Path
from datetime import date

import kagglehub
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    log_loss,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from collections import defaultdict, deque
import joblib
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_absolute_error
import numpy as np
from scipy.stats import poisson

START_DATE = "1994-01-01"
K_FACTOR_OPTIONS = [12, 16, 20, 24, 28, 32, 40]
HOME_ADVANTAGE_OPTIONS = [0, 25, 50, 65, 75, 100]
MAX_GOALS = 8
DRAW_WEIGHT_OPTIONS = [1.0, 1.2, 1.5, 1.8, 2.0, 2.5, 3.0]
DRAW_LOG_LOSS_TOLERANCE = 0.03
MACRO_F1_SELECTION_WEIGHT = 0.70
DRAW_RECALL_SELECTION_WEIGHT = 0.30
TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15
FEATURE_COLUMNS = [
    "home_matches",
    "away_matches",
    "home_win_rate",
    "away_win_rate",
    "home_avg_goals",
    "away_avg_goals",
    "win_rate_difference",
    "avg_goals_difference",
    "experience_difference",
    "home_recent_avg_points",
    "away_recent_avg_points",
    "home_recent_win_rate",
    "away_recent_win_rate",
    "home_recent_avg_goals_scored",
    "away_recent_avg_goals_scored",
    "home_recent_avg_goals_conceded",
    "away_recent_avg_goals_conceded",
    "home_recent_goal_difference",
    "away_recent_goal_difference",
    "home_elo",
    "away_elo",
    "neutral",
    "external_home_elo",
    "external_away_elo",
]


def determine_result(row):
    if row["home_score"] > row["away_score"]:
        return "home_win"
    if row["home_score"] < row["away_score"]:
        return "away_win"
    return "draw"

def load_results():
    path = kagglehub.dataset_download(
        "martj42/international-football-results-from-1872-to-2017"
    )

    df = pd.read_csv(Path(path) / "results.csv")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["home_score"] = pd.to_numeric(df["home_score"], errors="coerce")
    df["away_score"] = pd.to_numeric(df["away_score"], errors="coerce")

    df = df.dropna(
        subset=[
            "date",
            "home_team",
            "away_team",
            "home_score",
            "away_score",
        ]
    )
    df = df.drop_duplicates()
    df = df.sort_values("date").reset_index(drop=True)
    df = df[df["date"] >= START_DATE].reset_index(drop=True)
    df["result"] = df.apply(determine_result, axis=1)
    return df

df = load_results()


def add_external_elo(df):
    elo_path = Path(__file__).resolve().parent / "cleaned_elo.csv"

    elo_df = pd.read_csv(elo_path)
    elo_df["date"] = pd.to_datetime(elo_df["date"], errors="coerce")

    home_elo_df = elo_df[
        ["date", "team", "pre_match_rating"]
    ].rename(
        columns={
            "team": "home_team",
            "pre_match_rating": "external_home_elo",
        }
    )

    df = pd.merge_asof(
        df.sort_values("date"),
        home_elo_df.sort_values("date"),
        on="date",
        by="home_team",
        direction="backward",
    )

    away_elo_df = elo_df[
        ["date", "team", "pre_match_rating"]
    ].rename(
        columns={
            "team": "away_team",
            "pre_match_rating": "external_away_elo",
        }
    )

    df = pd.merge_asof(
        df.sort_values("date"),
        away_elo_df.sort_values("date"),
        on="date",
        by="away_team",
        direction="backward",
    )

    df["external_elo_difference"] = (
        df["external_home_elo"] - df["external_away_elo"]
    )

    return df

df = add_external_elo(df)


def calculate_recent_stats(stats):
    recent_points = stats["recent_points"]
    recent_goals_for = stats["recent_goals_for"]
    recent_goals_against = stats["recent_goals_against"]
    recent_match_count = len(recent_points)

    if recent_match_count == 0:
        return {
            "win_rate": 0,
            "avg_goals_scored": 0,
            "avg_goals_conceded": 0,
            "goal_difference": 0,
        }

    win_rate = sum(points == 3 for points in recent_points) / recent_match_count
    avg_goals_scored = sum(recent_goals_for) / recent_match_count
    avg_goals_conceded = sum(recent_goals_against) / recent_match_count

    return {
        "win_rate": win_rate,
        "avg_goals_scored": avg_goals_scored,
        "avg_goals_conceded": avg_goals_conceded,
        "goal_difference": avg_goals_scored - avg_goals_conceded,
    }


def build_training_features(df, home_advantage, k_factor):
    team_stats = defaultdict(
        lambda: {
            "matches": 0,
            "wins": 0,
            "draws": 0,
            "losses": 0,
            "goals_for": 0,
            "goals_against": 0,
            "recent_points": deque(maxlen=10),
            "recent_goals_for": deque(maxlen=10),
            "recent_goals_against": deque(maxlen=10),
            "elo": 1500.0,
        }
    )

    feature_rows = []

    for match in df.itertuples(index=False):
        home_team = match.home_team
        away_team = match.away_team

        home_stats = team_stats[home_team]
        away_stats = team_stats[away_team]
        home_recent = calculate_recent_stats(home_stats)
        away_recent = calculate_recent_stats(away_stats)

        feature_rows.append({
            "home_team": home_team,
            "away_team": away_team,
            "home_matches": home_stats["matches"],
            "away_matches": away_stats["matches"],
            "home_win_rate": (
                home_stats["wins"] / home_stats["matches"]
                if home_stats["matches"] > 0 else 0
            ),
            "away_win_rate": (
                away_stats["wins"] / away_stats["matches"]
                if away_stats["matches"] > 0 else 0
            ),
            "home_avg_goals": (
                home_stats["goals_for"] / home_stats["matches"]
                if home_stats["matches"] > 0 else 0
            ),
            "away_avg_goals": (
                away_stats["goals_for"] / away_stats["matches"]
                if away_stats["matches"] > 0 else 0
            ),
            "result": match.result,
            "home_recent_avg_points": (
                sum(home_stats["recent_points"]) / len(home_stats["recent_points"])
                if home_stats["recent_points"] else 0
            ),
            "away_recent_avg_points": (
                sum(away_stats["recent_points"]) / len(away_stats["recent_points"])
                if away_stats["recent_points"] else 0
            ),
            "home_recent_win_rate": home_recent["win_rate"],
            "away_recent_win_rate": away_recent["win_rate"],
            "home_recent_avg_goals_scored": home_recent["avg_goals_scored"],
            "away_recent_avg_goals_scored": away_recent["avg_goals_scored"],
            "home_recent_avg_goals_conceded": home_recent["avg_goals_conceded"],
            "away_recent_avg_goals_conceded": away_recent["avg_goals_conceded"],
            "home_recent_goal_difference": home_recent["goal_difference"],
            "away_recent_goal_difference": away_recent["goal_difference"],
            "home_elo": home_stats["elo"],
            "away_elo": away_stats["elo"],
            "neutral": int(match.neutral),
            "external_home_elo": match.external_home_elo,
            "external_away_elo": match.external_away_elo,
        })

        home_stats["matches"] += 1
        away_stats["matches"] += 1

        home_stats["goals_for"] += match.home_score
        home_stats["goals_against"] += match.away_score

        away_stats["goals_for"] += match.away_score
        away_stats["goals_against"] += match.home_score

        home_stats["recent_goals_for"].append(match.home_score)
        home_stats["recent_goals_against"].append(match.away_score)
        away_stats["recent_goals_for"].append(match.away_score)
        away_stats["recent_goals_against"].append(match.home_score)

        home_elo = home_stats["elo"]
        away_elo = away_stats["elo"]
        

        match_home_advantage = 0 if match.neutral else home_advantage

        expected_home = 1 / (
            1 + 10 ** ((away_elo - (home_elo + match_home_advantage)) / 400)
        )

        if match.result == "home_win":
            actual_home = 1.0
        elif match.result == "draw":
            actual_home = 0.5
        else:
            actual_home = 0.0

        elo_change = k_factor * (actual_home - expected_home)
        home_stats["elo"] += elo_change
        away_stats["elo"] -= elo_change

        if not pd.isna(match.external_home_elo):
            home_stats["external_elo"] = match.external_home_elo

        if not pd.isna(match.external_away_elo):
            away_stats["external_elo"] = match.external_away_elo

        if match.result == "home_win":
            home_stats["wins"] += 1
            away_stats["losses"] += 1
            home_stats["recent_points"].append(3)
            away_stats["recent_points"].append(0)
        elif match.result == "away_win":
            away_stats["wins"] += 1
            home_stats["losses"] += 1
            home_stats["recent_points"].append(0)
            away_stats["recent_points"].append(3)
        else:
            home_stats["draws"] += 1
            away_stats["draws"] += 1
            home_stats["recent_points"].append(1)
            away_stats["recent_points"].append(1)

    features_df = pd.DataFrame(feature_rows)

    features_df["win_rate_difference"] = (
        features_df["home_win_rate"] - features_df["away_win_rate"]
    )

    features_df["avg_goals_difference"] = (
        features_df["home_avg_goals"] - features_df["away_avg_goals"]
    )

    features_df["experience_difference"] = (
        features_df["home_matches"] - features_df["away_matches"]
    )

    features_df["external_home_elo"] = (
        features_df["external_home_elo"]
        .fillna(features_df["home_elo"])
    )

    features_df["external_away_elo"] = (
        features_df["external_away_elo"]
        .fillna(features_df["away_elo"])
    )

    return features_df, team_stats

def split_train_validation_test(features_df, df):
    X = features_df[FEATURE_COLUMNS]
    y = features_df["result"]

    train_end = int(len(features_df) * TRAIN_FRACTION)
    validation_end = int(
        len(features_df) * (TRAIN_FRACTION + VALIDATION_FRACTION)
    )

    home_goals = df["home_score"].reset_index(drop=True)
    away_goals = df["away_score"].reset_index(drop=True)

    return {
        "X": X,
        "y": y,
        "X_train": X.iloc[:train_end],
        "X_validation": X.iloc[train_end:validation_end],
        "X_test": X.iloc[validation_end:],
        "y_train": y.iloc[:train_end],
        "y_validation": y.iloc[train_end:validation_end],
        "y_test": y.iloc[validation_end:],
        "home_goals": home_goals,
        "away_goals": away_goals,
        "home_goals_train": home_goals.iloc[:train_end],
        "home_goals_validation": home_goals.iloc[train_end:validation_end],
        "home_goals_test": home_goals.iloc[validation_end:],
        "away_goals_train": away_goals.iloc[:train_end],
        "away_goals_validation": away_goals.iloc[train_end:validation_end],
        "away_goals_test": away_goals.iloc[validation_end:],
    }


def create_result_model(class_weight=None):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight=class_weight,
        )),
    ])


def tune_draw_weight(X_train, y_train, X_validation, y_validation):
    candidates = []

    for draw_weight in DRAW_WEIGHT_OPTIONS:
        candidate_class_weight = {
            "home_win": 1.0,
            "draw": draw_weight,
            "away_win": 1.0,
        }

        candidate_model = create_result_model(candidate_class_weight)
        candidate_model.fit(X_train, y_train)

        candidate_probabilities = candidate_model.predict_proba(X_validation)
        candidate_predictions = candidate_model.predict(X_validation)

        candidate_log_loss = log_loss(
            y_validation,
            candidate_probabilities,
            labels=candidate_model.classes_,
        )
        candidate_macro_f1 = f1_score(
            y_validation,
            candidate_predictions,
            average="macro",
            zero_division=0,
        )
        candidate_draw_recall = recall_score(
            y_validation,
            candidate_predictions,
            labels=["draw"],
            average=None,
            zero_division=0,
        )[0]

        candidates.append({
            "model": candidate_model,
            "draw_weight": draw_weight,
            "log_loss": candidate_log_loss,
            "macro_f1": candidate_macro_f1,
            "draw_recall": candidate_draw_recall,
        })

    minimum_log_loss = min(candidate["log_loss"] for candidate in candidates)
    eligible_candidates = [
        candidate
        for candidate in candidates
        if candidate["log_loss"]
        <= minimum_log_loss + DRAW_LOG_LOSS_TOLERANCE
    ]

    for candidate in candidates:
        candidate["selection_score"] = (
            MACRO_F1_SELECTION_WEIGHT * candidate["macro_f1"]
            + DRAW_RECALL_SELECTION_WEIGHT * candidate["draw_recall"]
        )
        candidate["eligible"] = (
            candidate["log_loss"]
            <= minimum_log_loss + DRAW_LOG_LOSS_TOLERANCE
        )

    best_candidate = max(
        eligible_candidates,
        key=lambda candidate: (
            candidate["selection_score"],
            candidate["draw_recall"],
            -candidate["log_loss"],
        ),
    )

    best_draw_weight = best_candidate["draw_weight"]
    best_model = best_candidate["model"]

    class_weight = {
        "home_win": 1.0,
        "draw": best_draw_weight,
        "away_win": 1.0,
    }

    public_candidates = [
        {key: value for key, value in candidate.items() if key != "model"}
        for candidate in candidates
    ]

    return best_model, class_weight, best_candidate, public_candidates


def evaluate_elo_settings(df, home_advantage, k_factor):
    features_df, _ = build_training_features(
        df,
        home_advantage=home_advantage,
        k_factor=k_factor,
    )

    splits = split_train_validation_test(features_df, df)

    _, _, best_candidate, _ = tune_draw_weight(
        splits["X_train"],
        splits["y_train"],
        splits["X_validation"],
        splits["y_validation"],
    )

    return best_candidate["log_loss"]

best_home_advantage = None
best_k_factor = None
best_elo_log_loss = float("inf")

for home_advantage in HOME_ADVANTAGE_OPTIONS:
    for k_factor in K_FACTOR_OPTIONS:
        current_log_loss = evaluate_elo_settings(
            df,
            home_advantage,
            k_factor,
        )

        print(
            "Home advantage:",
            home_advantage,
            "K factor:",
            k_factor,
            "Log loss:",
            current_log_loss,
        )

        if current_log_loss < best_elo_log_loss:
            best_elo_log_loss = current_log_loss
            best_home_advantage = home_advantage
            best_k_factor = k_factor

print("Best home advantage:", best_home_advantage)
print("Best K factor:", best_k_factor)
print("Best Elo-settings log loss:", best_elo_log_loss)

features_df, team_stats = build_training_features(
    df,
    home_advantage=best_home_advantage,
    k_factor=best_k_factor,
)

print(features_df.shape)

splits = split_train_validation_test(features_df, df)

X = splits["X"]
y = splits["y"]
X_train = splits["X_train"]
X_validation = splits["X_validation"]
X_test = splits["X_test"]
y_train = splits["y_train"]
y_validation = splits["y_validation"]
y_test = splits["y_test"]

home_goals = splits["home_goals"]
away_goals = splits["away_goals"]
home_goals_train = splits["home_goals_train"]
home_goals_validation = splits["home_goals_validation"]
home_goals_test = splits["home_goals_test"]
away_goals_train = splits["away_goals_train"]
away_goals_validation = splits["away_goals_validation"]
away_goals_test = splits["away_goals_test"]

def create_goal_model():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", PoissonRegressor(max_iter=2000)),
    ])

home_goals_model = create_goal_model()
away_goals_model = create_goal_model()

home_goals_model.fit(X_train, home_goals_train)
away_goals_model.fit(X_train, away_goals_train)

print("Train:", X_train.shape)
print("Validation:", X_validation.shape)
print("Test:", X_test.shape)

model, CLASS_WEIGHT, best_draw_metrics, draw_weight_results = tune_draw_weight(
    X_train,
    y_train,
    X_validation,
    y_validation,
)

best_draw_weight = best_draw_metrics["draw_weight"]
best_draw_weight_log_loss = best_draw_metrics["log_loss"]

print("\nDraw-weight validation results:")
for result in draw_weight_results:
    eligibility = "eligible" if result["eligible"] else "excluded by log loss"
    print(
        f"  Weight {result['draw_weight']:.1f}: "
        f"log loss={result['log_loss']:.4f}, "
        f"macro F1={result['macro_f1']:.4f}, "
        f"draw recall={result['draw_recall']:.2%} "
        f"({eligibility})"
    )

print("Best draw weight:", best_draw_weight)
print("Best draw-weight validation log loss:", best_draw_weight_log_loss)
print("Best draw-weight validation macro F1:", best_draw_metrics["macro_f1"])
print("Best draw-weight validation draw recall:", best_draw_metrics["draw_recall"])

final_model = create_result_model(CLASS_WEIGHT)
final_model.fit(X, y)

final_home_goals_model = create_goal_model()
final_away_goals_model = create_goal_model()

final_home_goals_model.fit(X, home_goals)
final_away_goals_model.fit(X, away_goals)


def build_match_features(home_team, away_team, neutral=False):
    if home_team not in team_stats:
        raise ValueError(f"Team not found: {home_team}")

    if away_team not in team_stats:
        raise ValueError(f"Team not found: {away_team}")

    home_stats = team_stats[home_team]
    away_stats = team_stats[away_team]
    home_recent = calculate_recent_stats(home_stats)
    away_recent = calculate_recent_stats(away_stats)

    home_matches = max(home_stats["matches"], 1)
    away_matches = max(away_stats["matches"], 1)

    home_win_rate = home_stats["wins"] / home_matches
    away_win_rate = away_stats["wins"] / away_matches

    home_avg_goals = home_stats["goals_for"] / home_matches
    away_avg_goals = away_stats["goals_for"] / away_matches
    external_home_elo = home_stats.get("external_elo", home_stats["elo"])
    external_away_elo = away_stats.get("external_elo", away_stats["elo"])

    return pd.DataFrame([{
        "home_matches": home_stats["matches"],
        "away_matches": away_stats["matches"],
        "home_win_rate": home_win_rate,
        "away_win_rate": away_win_rate,
        "home_avg_goals": home_avg_goals,
        "away_avg_goals": away_avg_goals,
        "win_rate_difference": home_win_rate - away_win_rate,
        "avg_goals_difference": home_avg_goals - away_avg_goals,
        "experience_difference": home_stats["matches"] - away_stats["matches"],
        "home_recent_avg_points": (
            sum(home_stats["recent_points"]) / len(home_stats["recent_points"])
            if home_stats["recent_points"] else 0
        ),
        "away_recent_avg_points": (
            sum(away_stats["recent_points"]) / len(away_stats["recent_points"])
            if away_stats["recent_points"] else 0
        ),
        "home_recent_win_rate": home_recent["win_rate"],
        "away_recent_win_rate": away_recent["win_rate"],
        "home_recent_avg_goals_scored": home_recent["avg_goals_scored"],
        "away_recent_avg_goals_scored": away_recent["avg_goals_scored"],
        "home_recent_avg_goals_conceded": home_recent["avg_goals_conceded"],
        "away_recent_avg_goals_conceded": away_recent["avg_goals_conceded"],
        "home_recent_goal_difference": home_recent["goal_difference"],
        "away_recent_goal_difference": away_recent["goal_difference"],
        "home_elo": home_stats["elo"],
        "away_elo": away_stats["elo"],
        "elo_difference": home_stats["elo"] - away_stats["elo"],
        "neutral": int(neutral),
        "external_home_elo": external_home_elo,
        "external_away_elo": external_away_elo,
        "external_elo_difference": external_home_elo - external_away_elo,
    }])


def poisson_probabilities_for_match(home_lambda, away_lambda):
    home_win = 0
    draw = 0
    away_win = 0

    for home_goals_value in range(MAX_GOALS + 1):
        for away_goals_value in range(MAX_GOALS + 1):
            probability = (
                poisson.pmf(home_goals_value, home_lambda)
                * poisson.pmf(away_goals_value, away_lambda)
            )

            if home_goals_value > away_goals_value:
                home_win += probability
            elif home_goals_value < away_goals_value:
                away_win += probability
            else:
                draw += probability

    total = home_win + draw + away_win

    return {
        "home_win": home_win / total,
        "draw": draw / total,
        "away_win": away_win / total,
    }

def predict_logistic(home_team, away_team, neutral=False):
    match_features = build_match_features(home_team, away_team, neutral)

    match_features = match_features.reindex(
        columns=final_model.feature_names_in_
    )

    probabilities = final_model.predict_proba(match_features)[0]

    return dict(zip(final_model.classes_, probabilities))

def predict_combined(home_team, away_team, neutral=False):
    logistic_prob = predict_logistic(home_team, away_team, neutral)
    match_features = build_match_features(home_team, away_team, neutral)

    match_features = match_features.reindex(
        columns=final_home_goals_model.feature_names_in_
    )

    home_lambda = final_home_goals_model.predict(match_features)[0]
    away_lambda = final_away_goals_model.predict(match_features)[0]
    poisson_prob = poisson_probabilities_for_match(home_lambda, away_lambda)

    return {
        label: (
            logistic_weight * logistic_prob[label]
            + poisson_weight * poisson_prob[label]
        )
        for label in logistic_prob
    }

logistic_validation_probabilities = model.predict_proba(X_validation)

def poisson_probabilities_for_matches(home_lambdas, away_lambdas, labels):
    poisson_probabilities = []

    for home_lambda, away_lambda in zip(home_lambdas, away_lambdas):
        probability_by_class = poisson_probabilities_for_match(
            home_lambda,
            away_lambda,
        )

        poisson_probabilities.append([
            probability_by_class[label]
            for label in labels
        ])

    return np.array(poisson_probabilities)

home_lambdas = home_goals_model.predict(X_validation)
away_lambdas = away_goals_model.predict(X_validation)

poisson_validation_probabilities = poisson_probabilities_for_matches(
    home_lambdas,
    away_lambdas,
    model.classes_,
)

def tune_blend_weight(
    logistic_probabilities,
    poisson_probabilities,
    y_validation,
    labels,
):
    candidates = []

    for logistic_weight in np.arange(0, 1.01, 0.05):
        weighted_probabilities = (
            logistic_weight * logistic_probabilities
            + (1 - logistic_weight) * poisson_probabilities
        )

        current_log_loss = log_loss(
            y_validation,
            weighted_probabilities,
            labels=labels,
        )
        predictions = labels[np.argmax(weighted_probabilities, axis=1)]
        macro_f1 = f1_score(
            y_validation,
            predictions,
            average="macro",
            zero_division=0,
        )
        draw_recall = recall_score(
            y_validation,
            predictions,
            labels=["draw"],
            average=None,
            zero_division=0,
        )[0]

        candidates.append({
            "logistic_weight": float(logistic_weight),
            "poisson_weight": float(1 - logistic_weight),
            "log_loss": current_log_loss,
            "macro_f1": macro_f1,
            "draw_recall": draw_recall,
        })

    minimum_log_loss = min(candidate["log_loss"] for candidate in candidates)

    for candidate in candidates:
        candidate["eligible"] = (
            candidate["log_loss"]
            <= minimum_log_loss + DRAW_LOG_LOSS_TOLERANCE
        )
        candidate["selection_score"] = (
            MACRO_F1_SELECTION_WEIGHT * candidate["macro_f1"]
            + DRAW_RECALL_SELECTION_WEIGHT * candidate["draw_recall"]
        )

    eligible_candidates = [
        candidate for candidate in candidates if candidate["eligible"]
    ]
    best_candidate = max(
        eligible_candidates,
        key=lambda candidate: (
            candidate["selection_score"],
            candidate["draw_recall"],
            -candidate["log_loss"],
        ),
    )

    return best_candidate, candidates


best_blend_metrics, blend_weight_results = tune_blend_weight(
    logistic_validation_probabilities,
    poisson_validation_probabilities,
    y_validation,
    model.classes_,
)

logistic_weight = best_blend_metrics["logistic_weight"]
poisson_weight = best_blend_metrics["poisson_weight"]
best_log_loss = best_blend_metrics["log_loss"]

print("Best logistic weight:", logistic_weight)
print("Best Poisson weight:", poisson_weight)
print("Best combined validation log loss:", best_log_loss)
print("Best combined validation macro F1:", best_blend_metrics["macro_f1"])
print("Best combined validation draw recall:", best_blend_metrics["draw_recall"])

# Retrain on the oldest 85% with the selected settings, then evaluate exactly
# once on the newest 15%.
development_end = len(X_train) + len(X_validation)
X_development = X.iloc[:development_end]
y_development = y.iloc[:development_end]
home_goals_development = home_goals.iloc[:development_end]
away_goals_development = away_goals.iloc[:development_end]

evaluation_model = create_result_model(CLASS_WEIGHT)
evaluation_model.fit(X_development, y_development)

evaluation_home_goals_model = create_goal_model()
evaluation_away_goals_model = create_goal_model()
evaluation_home_goals_model.fit(X_development, home_goals_development)
evaluation_away_goals_model.fit(X_development, away_goals_development)

logistic_test_probabilities = evaluation_model.predict_proba(X_test)
test_home_lambdas = evaluation_home_goals_model.predict(X_test)
test_away_lambdas = evaluation_away_goals_model.predict(X_test)
poisson_test_probabilities = poisson_probabilities_for_matches(
    test_home_lambdas,
    test_away_lambdas,
    evaluation_model.classes_,
)
combined_test_probabilities = (
    logistic_weight * logistic_test_probabilities
    + poisson_weight * poisson_test_probabilities
)
combined_test_predictions = evaluation_model.classes_[
    np.argmax(combined_test_probabilities, axis=1)
]

test_accuracy = accuracy_score(y_test, combined_test_predictions)
test_macro_f1 = f1_score(
    y_test,
    combined_test_predictions,
    average="macro",
    zero_division=0,
)
test_draw_recall = recall_score(
    y_test,
    combined_test_predictions,
    labels=["draw"],
    average=None,
    zero_division=0,
)[0]
test_log_loss = log_loss(
    y_test,
    combined_test_probabilities,
    labels=evaluation_model.classes_,
)
test_home_goals_mae = mean_absolute_error(
    home_goals_test,
    test_home_lambdas,
)
test_away_goals_mae = mean_absolute_error(
    away_goals_test,
    test_away_lambdas,
)

print("\nFinal test metrics (newest 15%):")
print("Accuracy:", test_accuracy)
print("Macro F1:", test_macro_f1)
print("Draw recall:", test_draw_recall)
print("Combined log loss:", test_log_loss)
print("Home goals MAE:", test_home_goals_mae)
print("Away goals MAE:", test_away_goals_mae)
print(classification_report(y_test, combined_test_predictions))
print("Baseline accuracy:", y_test.value_counts(normalize=True).max())

def predict_match(home_team, away_team, neutral=False):
    direct = predict_combined(home_team, away_team, neutral)

    if not neutral:
        return direct

    reverse = predict_combined(away_team, home_team, neutral)

    return {
        "home_win": (
            direct["home_win"] + reverse["away_win"]) / 2,
        "draw": (
            direct["draw"] + reverse["draw"]) / 2,
        "away_win": (
            direct["away_win"] + reverse["home_win"]) / 2,
    }


def display_prediction(home_team, away_team, neutral=False):
    prediction = predict_match(home_team, away_team, neutral)

    print(f"\n{home_team} vs {away_team}")
    print(f"{home_team} won: {prediction['home_win']:.2%}")
    print(f"Draw: {prediction['draw']:.2%}")
    print(f"{away_team} won: {prediction['away_win']:.2%}")

    most_likely = max(prediction, key=prediction.get)

    labels = {
        "home_win": home_team,
        "draw": "Draw",
        "away_win": away_team,
    }

    print(f"Most likely result: {labels[most_likely]}")



artifact = {
    "artifact_version": 1,
    "trained_on": date.today().isoformat(),
    "scikit_learn_version": sklearn.__version__,
    "training_match_count": len(df),
    "training_data_start": df["date"].min().date().isoformat(),
    "training_data_end": df["date"].max().date().isoformat(),
    "model": final_model,
    "home_goals_model": final_home_goals_model,
    "away_goals_model": final_away_goals_model,
    "team_stats": dict(team_stats),
    "logistic_weight": logistic_weight,
    "poisson_weight": poisson_weight,
    "class_weight": CLASS_WEIGHT,
    "best_draw_weight": best_draw_weight,
    "best_draw_weight_log_loss": best_draw_weight_log_loss,
    "best_draw_weight_macro_f1": best_draw_metrics["macro_f1"],
    "best_draw_weight_draw_recall": best_draw_metrics["draw_recall"],
    "draw_weight_results": draw_weight_results,
    "best_home_advantage": best_home_advantage,
    "best_k_factor": best_k_factor,
    "best_elo_log_loss": best_elo_log_loss,
    "best_combined_log_loss": best_log_loss,
    "best_combined_macro_f1": best_blend_metrics["macro_f1"],
    "best_combined_draw_recall": best_blend_metrics["draw_recall"],
    "blend_weight_results": blend_weight_results,
    "test_accuracy": test_accuracy,
    "test_macro_f1": test_macro_f1,
    "test_draw_recall": test_draw_recall,
    "test_log_loss": test_log_loss,
    "test_home_goals_mae": test_home_goals_mae,
    "test_away_goals_mae": test_away_goals_mae,
    "train_fraction": TRAIN_FRACTION,
    "validation_fraction": VALIDATION_FRACTION,
    "test_fraction": 1 - TRAIN_FRACTION - VALIDATION_FRACTION,
    "feature_columns": FEATURE_COLUMNS,
    "max_goals": MAX_GOALS,
    "top_score_count": 5,
}

MODEL_PATH = Path(__file__).resolve().parent / "fifa_predictor.joblib"
TEMP_MODEL_PATH = MODEL_PATH.with_name(f"{MODEL_PATH.name}.tmp")

print("Saving model at:", MODEL_PATH)

joblib.dump(artifact, TEMP_MODEL_PATH)
TEMP_MODEL_PATH.replace(MODEL_PATH)
