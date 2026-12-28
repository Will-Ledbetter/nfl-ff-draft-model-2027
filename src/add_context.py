"""Build player-season context from nflverse rosters: team at start/end of season, draft pick, entry year.

Input : data/raw/rosters/roster_<season>.parquet (saved copies of the nflverse roster releases)
Output: data/context.parquet (player_id = gsis_id, season, team_start, team_end, draft_number, entry_year)
team_start (club on the week-1 depth chart, NaN if absent) is what is known at draft time; team_end is only used for the PRIOR season.
draft_number is constant per player, so it is filled across seasons; undrafted players stay NaN.
"""
import glob
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
frames = []
for f in sorted(glob.glob(f"{ROOT}/data/raw/rosters/roster_*.parquet")):
    r = pd.read_parquet(f, columns=["gsis_id", "season", "week", "team", "draft_number", "entry_year"])
    frames.append(r.dropna(subset=["gsis_id", "team"]))
r = pd.concat(frames).rename(columns={"gsis_id": "player_id"})
r["week"] = r.week.fillna(0)
for c in ("draft_number", "entry_year"):
    r[c] = pd.to_numeric(r[c], errors="coerce")  # some seasons store these as text
r = r.sort_values(["player_id", "season", "week"])
g = r.groupby(["player_id", "season"])
ctx = g.agg(team_end=("team", "last")).reset_index()
# team_start = club on the week-1 depth chart (the opening-day roster, known when you draft). The saved roster
# files hold ONE row per player-season (not per week), so they cannot give a start-of-season team. Players who are not
# on a week-1 depth chart (signed or traded later) stay NaN rather than leaking an in-season move.
frames_d = []
os.makedirs(f"{ROOT}/data/raw/extras", exist_ok=True)
games_path = f"{ROOT}/data/raw/extras/games.parquet"
if not os.path.exists(games_path):
    pd.read_parquet("https://github.com/nflverse/nflverse-data/releases/download/schedules/games.parquet").to_parquet(games_path)
games = pd.read_parquet(games_path)
opener = games[(games.game_type == "REG") & (games.week == 1)].groupby("season").gameday.min()
for y in range(2010, 2027):
    path = f"{ROOT}/data/raw/extras/depth_{y}.parquet"
    if not os.path.exists(path):
        pd.read_parquet(f"https://github.com/nflverse/nflverse-data/releases/download/depth_charts/depth_charts_{y}.parquet"
                        ).to_parquet(path)
    d = pd.read_parquet(path)
    if "club_code" in d.columns:                      # 2010-2024: weekly charts, take week 1
        d = d[d.week == 1][["gsis_id", "club_code"]].assign(season=y)
    else:                                             # 2025+: daily snapshots, take the last one on/before opening day
        d["day"] = d.dt.str[:10]
        d = d[d.day <= str(opener.get(y, "0000"))]
        d = d.sort_values("day").drop_duplicates("gsis_id", keep="last")[["gsis_id", "team"]]
        d = d.rename(columns={"team": "club_code"}).assign(season=y)
    frames_d.append(d)
dc = pd.concat(frames_d)
dc = dc[dc.gsis_id.notna() & dc.club_code.notna()]
start = (dc.groupby(["gsis_id", "season"]).club_code.agg(lambda x: x.mode().iloc[0]).rename("team_start")
         .reset_index().rename(columns={"gsis_id": "player_id"}))
ctx = ctx.merge(start, on=["player_id", "season"], how="left")
# franchise moves / code differences between the two sources
FIX = {"OAK": "LV", "SD": "LAC", "STL": "LA", "LAR": "LA", "JAC": "JAX", "WSH": "WAS"}
for c in ("team_start", "team_end"):
    ctx[c] = ctx[c].replace(FIX)
per_player = r.groupby("player_id").agg(draft_number=("draft_number", "max"),
                                        entry_year=("entry_year", "min")).reset_index()
ctx = ctx.merge(per_player, on="player_id", how="left")
ctx.to_parquet(f"{ROOT}/data/context.parquet")
print(len(ctx), "player-seasons")
