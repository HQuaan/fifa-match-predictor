import subprocess
import sys
import unittest
from pathlib import Path

import predict


PROJECT_DIR = Path(__file__).resolve().parent


class PredictionTests(unittest.TestCase):
    def test_match_features_match_saved_model_schema(self):
        features = predict.build_match_features("Argentina", "France", neutral=True)
        expected_columns = list(predict.final_model.feature_names_in_)

        self.assertEqual(list(features.reindex(columns=expected_columns)), expected_columns)
        self.assertFalse(features[expected_columns].isna().any().any())

    def test_probabilities_sum_to_one(self):
        result = predict.predict_match("Argentina", "France", neutral=True)

        self.assertAlmostEqual(sum(result["probabilities"].values()), 1.0, places=10)

    def test_scoreline_probabilities_sum_to_one(self):
        scores = predict.score_probabilities_for_match(1.3, 0.9)

        self.assertAlmostEqual(sum(probability for _, probability in scores), 1.0)

    def test_neutral_prediction_is_symmetric(self):
        direct = predict.predict_match("Argentina", "France", neutral=True)
        reverse = predict.predict_match("France", "Argentina", neutral=True)

        self.assertAlmostEqual(
            direct["probabilities"]["home_win"],
            reverse["probabilities"]["away_win"],
        )
        self.assertAlmostEqual(
            direct["probabilities"]["draw"],
            reverse["probabilities"]["draw"],
        )
        self.assertAlmostEqual(
            direct["expected_home_goals"],
            reverse["expected_away_goals"],
        )

    def test_same_team_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "must be different"):
            predict.predict_match("Argentina", "Argentina")

    def test_invalid_cli_input_returns_failure(self):
        result = subprocess.run(
            [sys.executable, "predict.py", "Argentina", "NotATeam"],
            cwd=PROJECT_DIR,
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Team not found", result.stderr)


if __name__ == "__main__":
    unittest.main()
