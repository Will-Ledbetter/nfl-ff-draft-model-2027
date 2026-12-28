"""Free extra signals from nflverse (open data; credit nflverse when publishing).

Builds data/extras.parquet with one row per (player_id = gsis_id, season):
  snap_pct      mean share of team offensive snaps over games played (regular season)
  off_snaps     total offensive snaps
  inj_out_wks   weeks listed Out/Doubtful on the injury report
  inj_q_wks     weeks listed Questionable
and data/team_env.parquet with one row per (team, season): points scored / allowed per game, mean game total line.
All of these are used only as PRIOR-season features, so they are known at draft time.
"""
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = "https://github.com/nflverse/nflverse-data/releases/download/"
RAW = f"{ROOT}/data/raw/extras"


def cached(rel, name):
    path = f"{RAW}/{name}.parquet"
    if not os.path.exists(path):
        pd.read_parquet(B + rel).to_parquet(path)
    return pd.read_parquet(path)


# id bridge: pfr_id (snap counts) -> gsis_id, from the saved roster files
ros = pd.concat([pd.read_parquet(f"{ROOT}/data/raw/rosters/roster_{y}.parquet", columns=["gsis_id", "pfr_id"])
                 for y in range(2012, 2027)]).dropna().drop_duplicates("pfr_id")
pfr2gsis = dict(zip(ros.pfr_id, ros.gsis_id))

snaps = pd.concat([cached(f"snap_counts/snap_counts_{y}.parquet", f"snaps_{y}") for y in range(2012, 2027)])
snaps = snaps[snaps.game_type == "REG"].copy()
snaps["player_id"] = snaps.pfr_player_id.map(pfr2gsis)
sn = (snaps.dropna(subset=["player_id"]).query("offense_snaps > 0")
      .groupby(["player_id", "season"]).agg(snap_pct=("offense_pct", "mean"), off_snaps=("offense_snaps", "sum")).reset_index())

inj = pd.concat([cached(f"injuries/injuries_{y}.parquet", f"inj_{y}") for y in range(2012, 2027)])
inj = inj[(inj.game_type == "REG")].dropna(subset=["gsis_id"])
inj["out"] = inj.report_status.isin(["Out", "Doubtful"])
inj["q"] = inj.report_status.eq("Questionable")
ij = inj.groupby(["gsis_id", "season", "week"]).agg(out=("out", "max"), q=("q", "max")).reset_index()
ij = ij.groupby(["gsis_id", "season"]).agg(inj_out_wks=("out", "sum"), inj_q_wks=("q", "sum")).reset_index()
ij = ij.rename(columns={"gsis_id": "player_id"})

ex = sn.merge(ij, on=["player_id", "season"], how="outer")
ex[["inj_out_wks", "inj_q_wks"]] = ex[["inj_out_wks", "inj_q_wks"]].fillna(0)  # not on the report = healthy
ex.to_parquet(f"{ROOT}/data/extras.parquet")

g = cached("schedules/games.parquet", "games")
g = g[(g.game_type == "REG") & g.home_score.notna()]
home = g.rename(columns={"home_team": "team", "home_score": "pf", "away_score": "pa"})[["season", "team", "pf", "pa", "total_line"]]
away = g.rename(columns={"away_team": "team", "away_score": "pf", "home_score": "pa"})[["season", "team", "pf", "pa", "total_line"]]
FIX = {"OAK": "LV", "SD": "LAC", "STL": "LA", "LAR": "LA", "JAC": "JAX", "WSH": "WAS"}  # same as add_context.py
home["team"], away["team"] = home.team.replace(FIX), away.team.replace(FIX)
te = pd.concat([home, away]).groupby(["team", "season"]).agg(team_pf=("pf", "mean"), team_pa=("pa", "mean"),
                                                            team_total_line=("total_line", "mean")).reset_index()
te.to_parquet(f"{ROOT}/data/team_env.parquet")
print(len(ex), "player-seasons;", len(te), "team-seasons;", ex.season.min(), "-", ex.season.max())
