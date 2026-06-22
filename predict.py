import joblib
import pandas as pd
import argparse
from math import exp, factorial
from pathlib import Path
from difflib import get_close_matches

MODEL_PATH = Path(__file__).resolve().parent / "fifa_predictor.joblib"

artifact = joblib.load(MODEL_PATH)

final_model = artifact["model"]
team_stats = artifact["team_stats"]
home_goals_model = artifact["home_goals_model"]
away_goals_model = artifact["away_goals_model"]
logistic_weight = artifact.get("logistic_weight", 0.5)
poisson_weight = artifact.get("poisson_weight", 0.5)
max_goals = artifact.get("max_goals", 8)
top_score_count = artifact.get("top_score_count", 5)
feature_columns = artifact.get("feature_columns", list(final_model.feature_names_in_))

def validate_team(team):
    if team in team_stats:
        return

    suggestions = get_close_matches(
        team,
        team_stats.keys(),
        n=5,
        cutoff=0.6,
    )

    message = f"Team not found: {team}"

    if suggestions:
        message += "\nDid you mean one of these?"
        for suggestion in suggestions:
            message += f"\n  - {suggestion}"

    raise ValueError(message)


def calculate_recent_stats(stats):
    recent_points = stats.get("recent_points", [])
    recent_goals_for = stats.get("recent_goals_for", [])
    recent_goals_against = stats.get("recent_goals_against", [])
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


def build_match_features(home_team, away_team, neutral=False):
    validate_team(home_team)
    validate_team(away_team)

    if home_team == away_team:
        raise ValueError("Home team and away team must be different")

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

    external_home_elo = home_stats.get(
        "external_elo",
        home_stats["elo"],
    )

    external_away_elo = away_stats.get(
        "external_elo",
        away_stats["elo"],
    )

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
        "neutral": int(neutral),
        "external_home_elo": external_home_elo,
        "external_away_elo": external_away_elo,
    }])


def predict_logistic(match_features):
    model_features = match_features.reindex(
        columns=final_model.feature_names_in_
    )

    probabilities = final_model.predict_proba(model_features)[0]

    return dict(zip(final_model.classes_, probabilities))


def poisson_probability(goals, expected_goals):
    return (
        exp(-expected_goals)
        * expected_goals ** goals
        / factorial(goals)
    )


def score_probabilities_for_match(
    expected_home_goals,
    expected_away_goals,
    max_goals=max_goals,
):
    score_probabilities = []

    for home_goals in range(max_goals + 1):
        for away_goals in range(max_goals + 1):
            probability = (
                poisson_probability(home_goals, expected_home_goals)
                * poisson_probability(away_goals, expected_away_goals)
            )

            score_probabilities.append(
                ((home_goals, away_goals), probability)
            )

    total = sum(probability for _, probability in score_probabilities)

    return sorted(
        [
            (score, probability / total)
            for score, probability in score_probabilities
        ],
        key=lambda item: item[1],
        reverse=True,
    )


def calculate_poisson_outcomes(score_predictions):
    home_win = 0
    draw = 0
    away_win = 0

    for (home_goals, away_goals), probability in score_predictions:
        if home_goals > away_goals:
            home_win += probability
        elif home_goals < away_goals:
            away_win += probability
        else:
            draw += probability

    return {
        "home_win": home_win,
        "draw": draw,
        "away_win": away_win,
    }


def combine_probabilities(logistic_probabilities, poisson_probabilities):
    return {
        result: (
            logistic_weight * logistic_probabilities[result]
            + poisson_weight * poisson_probabilities[result]
        )
        for result in ("home_win", "draw", "away_win")
    }


def predict(home_team, away_team, neutral=False):
    match_features = build_match_features(home_team, away_team, neutral)
    goal_features = match_features.reindex(
        columns=home_goals_model.feature_names_in_
    )

    expected_home_goals = home_goals_model.predict(goal_features)[0]
    expected_away_goals = away_goals_model.predict(goal_features)[0]

    logistic_probabilities = predict_logistic(match_features)
    score_predictions = score_probabilities_for_match(
        expected_home_goals,
        expected_away_goals,
    )
    poisson_probabilities = calculate_poisson_outcomes(score_predictions)

    return {
        "probabilities": combine_probabilities(
            logistic_probabilities,
            poisson_probabilities,
        ),
        "logistic_probabilities": logistic_probabilities,
        "poisson_probabilities": poisson_probabilities,
        "expected_home_goals": expected_home_goals,
        "expected_away_goals": expected_away_goals,
        "score_predictions": score_predictions,
    }


def predict_match(home_team, away_team, neutral=False):
    direct = predict(home_team, away_team, neutral)

    if not neutral:
        return direct

    reverse = predict(away_team, home_team, neutral)

    return {
        "probabilities": {
            "home_win": (
                direct["probabilities"]["home_win"]
                + reverse["probabilities"]["away_win"]
            ) / 2,
            "draw": (
                direct["probabilities"]["draw"]
                + reverse["probabilities"]["draw"]
            ) / 2,
            "away_win": (
                direct["probabilities"]["away_win"]
                + reverse["probabilities"]["home_win"]
            ) / 2,
        },
        "expected_home_goals": (
            direct["expected_home_goals"]
            + reverse["expected_away_goals"]
        ) / 2,
        "expected_away_goals": (
            direct["expected_away_goals"]
            + reverse["expected_home_goals"]
        ) / 2,
    }


def display_prediction(
    home_team,
    away_team,
    neutral=False,
    top_score_count=top_score_count,
    show_model_details=False,
):
    prediction = predict_match(home_team, away_team, neutral)
    probabilities = prediction["probabilities"]

    score_predictions = prediction.get("score_predictions")

    if score_predictions is None:
        score_predictions = score_probabilities_for_match(
            prediction["expected_home_goals"],
            prediction["expected_away_goals"],
        )

    most_likely_score, score_probability = score_predictions[0]
    most_likely_result = max(probabilities, key=probabilities.get)

    labels = {
        "home_win": home_team,
        "draw": "Draw",
        "away_win": away_team,
    }

    print(f"\n{home_team} vs {away_team}")
    print(
        f"{home_team} expected goals: "
        f"{prediction['expected_home_goals']:.2f}"
    )
    print(
        f"{away_team} expected goals: "
        f"{prediction['expected_away_goals']:.2f}"
    )

    print(f"{home_team} won: {probabilities['home_win']:.2%}")
    print(f"Draw: {probabilities['draw']:.2%}")
    print(f"{away_team} won: {probabilities['away_win']:.2%}")

    print(f"Most likely result: {labels[most_likely_result]}")
    print(
        f"Most likely score: "
        f"{most_likely_score[0]}-{most_likely_score[1]} "
        f"({score_probability:.2%})"
    )

    print(f"Top {top_score_count} most likely scores:")
    for score, probability in score_predictions[:top_score_count]:
        print(f"  {score[0]}-{score[1]}: {probability:.2%}")

    if show_model_details:
        print("\nModel details:")
        if artifact.get("trained_on"):
            print(f"Trained on: {artifact['trained_on']}")
        if artifact.get("training_match_count"):
            print(f"Training matches: {artifact['training_match_count']}")
        if artifact.get("training_data_start") and artifact.get("training_data_end"):
            print(
                "Training period: "
                f"{artifact['training_data_start']} to {artifact['training_data_end']}"
            )
        print(f"Features: {len(feature_columns)}")
        print(f"Logistic weight: {logistic_weight:.2f}")
        print(f"Poisson weight: {poisson_weight:.2f}")
        print(f"Max goals: {max_goals}")
        if artifact.get("test_accuracy") is not None:
            print(f"Test accuracy: {artifact['test_accuracy']:.2%}")
        if artifact.get("test_macro_f1") is not None:
            print(f"Test macro F1: {artifact['test_macro_f1']:.4f}")
        if artifact.get("test_draw_recall") is not None:
            print(f"Test draw recall: {artifact['test_draw_recall']:.2%}")
        if artifact.get("test_log_loss") is not None:
            print(f"Test log loss: {artifact['test_log_loss']:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Predict an international football match"
    )

    parser.add_argument(
        "--top-scores",
        type=int,
        default=top_score_count,
        help="Number of likely scorelines to display",
    )

    parser.add_argument(
        "--show-model-details",
        action="store_true",
        help="Show saved model settings",
    )

    parser.add_argument(
        "--list-teams",
        action="store_true",
        help="List all teams available in the saved model",
    )

    parser.add_argument(
        "--filter",
        help="Only show teams containing this text when using --list-teams",
    )

    parser.add_argument("home_team", nargs="?", help="Home team name")
    parser.add_argument("away_team", nargs="?", help="Away team name")
    
    parser.add_argument(
        "--neutral",
        action="store_true",
        help="The match is played at a neutral venue",
    )

    args = parser.parse_args()

    if args.top_scores < 1:
        parser.error("--top-scores must be at least 1")

    if args.list_teams:
        if args.home_team or args.away_team:
            parser.error("--list-teams cannot be used with home_team or away_team")

        teams = sorted(team_stats)

        if args.filter:
            filter_text = args.filter.lower()
            teams = [
                team for team in teams
                if filter_text in team.lower()
            ]

        for team in teams:
            print(team)

        raise SystemExit(0)

    if not args.home_team or not args.away_team:
        parser.error("home_team and away_team are required unless --list-teams is used")

    try:
        display_prediction(
            args.home_team,
            args.away_team,
            neutral=args.neutral,
            top_score_count=args.top_scores,
            show_model_details=args.show_model_details,
        )
    except ValueError as error:
        parser.error(str(error))
