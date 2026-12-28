"""Build the modeling table: features from season N-1 (and N-2) predict pts_half in season N.

Only complete seasons are used as targets. A player needs a stat line in N-1 to be a row, and one in N
to have a target; players with no season-N line (retired, injured all year, benched) are dropped, which
makes the target slightly optimistic. Documented in notebook 02.
"""
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def season_games(season):
    """Regular-season games per team: 16 through 2020, 17 from 2021."""
    return 16 if season < 2021 else 17

STATS = ["games", "attempts", "completions", "passing_yards", "passing_tds", "interceptions", "carries",
         "rushing_yards", "rushing_tds", "targets", "receptions", "receiving_yards", "receiving_tds",
         "fumbles_lost", "pts_half"]


def build(path=None, min_frac=0.75):
    """min_frac: a player-season only counts if games >= min_frac * season length (applied to BOTH the
    feature season and the target season). Filtering the target season drops injured/benched seasons, so
    scores on this table are optimistic for a real draft; set min_frac=0 to see the unfiltered table."""
    d = pd.read_parquet(path or f"{ROOT}/data/player_seasons_all.parquet").sort_values(["player_id", "season"])
    d["ppg"] = d.pts_half / d.games.clip(lower=1)
    d["full_enough"] = d.games >= min_frac * d.season.map(season_games)
    g = d.groupby("player_id")
    prev = d[["player_id", "season"] + STATS + ["ppg", "age", "years_exp", "position", "full_enough"]].copy()
    prev["season"] += 1                       # season N-1 stats become features for season N
    prev = prev.rename(columns={c: f"prev_{c}" for c in STATS + ["ppg"]})
    prev = prev.rename(columns={"age": "age_prev", "years_exp": "exp_prev", "full_enough": "prev_full"})
    prev2 = d[["player_id", "season", "pts_half", "games"]].copy()
    prev2["season"] += 2                      # season N-2
    prev2 = prev2.rename(columns={"pts_half": "prev2_pts_half", "games": "prev2_games"})
    t = d[d.complete_season & d.full_enough][["player_id", "season", "player_name", "pts_half"]].rename(columns={"pts_half": "target"})
    m = t.merge(prev, on=["player_id", "season"], how="inner")
    m = m[m.prev_full].drop(columns="prev_full")
    m = m.merge(prev2, on=["player_id", "season"], how="left")
    m["age"] = m.age_prev + 1
    m["exp"] = m.exp_prev + 1
    m["pts_2yr_avg"] = m[["prev_pts_half", "prev2_pts_half"]].mean(axis=1)
    return m


def split(m):
    """Time-based split by target season. Never random."""
    return m[m.season <= 2022], m[m.season == 2023], m[m.season >= 2024]
