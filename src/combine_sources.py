"""Combine nflverse (2010-2024) and Sleeper (2025+) player-seasons into one table.

Sleeper ids are bridged to nflverse gsis ids using the sleeper_id column in the nflverse rosters
(2024-2026 rosters). Players with no bridge keep a "sleeper:<id>" id so they are not dropped,
but they have no pre-2025 history.
Output: data/player_seasons_all.parquet
"""
import os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URL = "https://github.com/nflverse/nflverse-data/releases/download/rosters/roster_{y}.parquet"

nv = pd.read_parquet(f"{ROOT}/data/player_seasons.parquet")
nv["fumbles_lost"] = nv.rushing_fumbles_lost + nv.receiving_fumbles_lost + nv.sack_fumbles_lost
nv["pass_2pt"], nv["rush_2pt"], nv["rec_2pt"] = (nv.passing_2pt_conversions, nv.rushing_2pt_conversions,
                                                 nv.receiving_2pt_conversions)
# same formula as Sleeper rows so both sources are scored identically
nv["pts_half"] = (0.04 * nv.passing_yards + 4 * nv.passing_tds - 2 * nv.interceptions
                  + 0.1 * (nv.rushing_yards + nv.receiving_yards) + 6 * (nv.rushing_tds + nv.receiving_tds)
                  + 0.5 * nv.receptions - 2 * nv.fumbles_lost + 2 * (nv.pass_2pt + nv.rush_2pt + nv.rec_2pt))
nv["source"] = "nflverse"
nv["complete_season"] = True

sl = pd.read_parquet(f"{ROOT}/data/player_seasons_sleeper.parquet")
rost = []
for y in (2024, 2025, 2026):
    r = pd.read_parquet(URL.format(y=y), columns=["gsis_id", "sleeper_id", "birth_date", "years_exp", "week"])
    r["season"] = y
    # age on Sept 1 of that season
    r["age"] = (pd.Timestamp(year=y, month=9, day=1) - pd.to_datetime(r.birth_date)).dt.days / 365.25
    rost.append(r)
rost = pd.concat(rost).dropna(subset=["gsis_id", "sleeper_id"])
rost["sleeper_id"] = rost.sleeper_id.astype(float).astype(int).astype(str)
# per-season roster age/experience (last roster row of the season), so the feature means the same
# thing as in the nflverse rows instead of Sleeper's "as of today" snapshot
rost = rost.sort_values("week").drop_duplicates(["sleeper_id", "season"], keep="last")
sl = sl.drop(columns=["gsis_id", "age", "years_exp"]).merge(
    rost[["sleeper_id", "season", "gsis_id", "age", "years_exp"]],
    left_on=["player_id", "season"], right_on=["sleeper_id", "season"], how="left")
sl["player_id"] = sl.gsis_id.fillna("sleeper:" + sl.player_id)

cols = ["player_id", "player_name", "position", "season", "age", "years_exp", "games", "attempts", "completions",
        "passing_yards", "passing_tds", "interceptions", "carries", "rushing_yards", "rushing_tds", "targets",
        "receptions", "receiving_yards", "receiving_tds", "fumbles_lost", "pts_half", "source", "complete_season"]
# a season is complete only if its latest week is >= 17 (2026 is in progress through week 16)
LAST_COMPLETE = 2025
sl["complete_season"] = sl.season <= LAST_COMPLETE
allp = pd.concat([nv[cols], sl[cols]], ignore_index=True)
n0 = len(allp)
allp = allp.drop_duplicates(["player_id", "season"], keep="first")
print("duplicate player-seasons dropped:", n0 - len(allp))
allp.to_parquet(f"{ROOT}/data/player_seasons_all.parquet")
print(allp.groupby("source").season.agg(["min", "max", "count"]))
print("unbridged sleeper rows:", allp.player_id.str.startswith("sleeper:").sum())
