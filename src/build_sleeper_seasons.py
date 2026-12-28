"""Aggregate Sleeper weekly stats (2025+) to player-seasons with the same columns as notebook 01.

Input : data/raw/sleeper_players.json, data/raw/weekly/<season>_<week>.json
Output: data/player_seasons_sleeper.parquet
Half PPR is recomputed from components so it matches the nflverse rows.
"""
import glob, json, os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POS = ["QB", "RB", "WR", "TE"]
# Sleeper stat key -> shared column name
MAP = {"pass_att": "attempts", "pass_cmp": "completions", "pass_yd": "passing_yards",
       "pass_td": "passing_tds", "pass_int": "interceptions", "rush_att": "carries",
       "rush_yd": "rushing_yards", "rush_td": "rushing_tds", "rec_tgt": "targets",
       "rec": "receptions", "rec_yd": "receiving_yards", "rec_td": "receiving_tds",
       "fum_lost": "fumbles_lost", "pass_2pt": "pass_2pt", "rush_2pt": "rush_2pt", "rec_2pt": "rec_2pt"}

players = json.load(open(f"{ROOT}/data/raw/sleeper_players.json"))
meta = {pid: p for pid, p in players.items() if p.get("position") in POS}

rows = []
for f in sorted(glob.glob(f"{ROOT}/data/raw/weekly/*.json")):
    season, week = os.path.basename(f)[:-5].split("_")
    for pid, st in json.load(open(f)).items():
        if pid in meta and st.get("gp", 0) >= 1:
            r = {v: st.get(k, 0.0) for k, v in MAP.items()}
            r.update(player_id=pid, season=int(season), week=int(week), games=1)
            rows.append(r)

w = pd.DataFrame(rows)
df = w.drop(columns="week").groupby(["player_id", "season"], as_index=False).sum()
df["weeks_played"] = df["games"]
df["player_name"] = df.player_id.map(lambda i: meta[i].get("full_name"))
df["position"] = df.player_id.map(lambda i: meta[i]["position"])
df["age"] = df.player_id.map(lambda i: meta[i].get("age"))
df["years_exp"] = df.player_id.map(lambda i: meta[i].get("years_exp"))
df["gsis_id"] = df.player_id.map(lambda i: meta[i].get("gsis_id"))
df["pts_half"] = (0.04 * df.passing_yards + 4 * df.passing_tds - 2 * df.interceptions
                  + 0.1 * (df.rushing_yards + df.receiving_yards) + 6 * (df.rushing_tds + df.receiving_tds)
                  + 0.5 * df.receptions - 2 * df.fumbles_lost
                  + 2 * (df.pass_2pt + df.rush_2pt + df.rec_2pt))
df["source"] = "sleeper"
df.to_parquet(f"{ROOT}/data/player_seasons_sleeper.parquet")
print(df.groupby("season").size().to_dict(), "max week:", w.week.max())
print(df[df.season == 2025].nlargest(5, "pts_half")[["player_name", "position", "games", "pts_half"]])
