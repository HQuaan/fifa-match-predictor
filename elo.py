from pathlib import Path

import kagglehub
import pandas as pd

elo_path = kagglehub.dataset_download(
    "saifalnimri/international-football-elo-ratings"
)

elo_df = pd.read_csv(Path(elo_path) / "eloratings.csv")

elo_df["date"] = pd.to_datetime(
    elo_df["date"],
    format="mixed",
    errors="coerce",
)

elo_df["rating"] = pd.to_numeric(elo_df["rating"], errors="coerce")
elo_df["change"] = pd.to_numeric(elo_df["change"], errors="coerce")

elo_df["pre_match_rating"] = elo_df["rating"] - elo_df["change"]

elo_df = elo_df.dropna(
    subset=["date", "team", "pre_match_rating"]
)

OUTPUT_PATH = Path(__file__).resolve().parent / "cleaned_elo.csv"
elo_df.to_csv(OUTPUT_PATH, index=False)

print("Saved cleaned Elo ratings to:", OUTPUT_PATH)
