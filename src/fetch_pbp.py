"""Download nflverse play-by-play (2010 to latest) and keep only the columns the team-style features need.
Idempotent: skips seasons already saved. Source: nflverse-data releases (CC-BY 4.0)."""
import io
import os
import time
import urllib.request

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{ROOT}/data/raw/pbp"
COLS = ["game_id", "season", "week", "season_type", "posteam", "defteam", "play_type", "down", "ydstogo", "yardline_100", "qtr",
        "game_seconds_remaining", "wp", "epa", "success", "pass_oe", "xpass", "passer_player_id", "posteam_score_post",
        "total_home_score", "total_away_score", "home_team", "away_team", "pass", "rush", "sack", "qb_dropback"]
os.makedirs(OUT, exist_ok=True)
for y in range(2010, 2027):
    path = f"{OUT}/{y}.parquet"
    if os.path.exists(path):
        continue
    url = f"https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{y}.parquet"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "fantasy-draft-model"})
        raw = urllib.request.urlopen(req, timeout=120).read()
    except Exception as e:
        print(y, "skipped:", type(e).__name__)
        continue
    df = pd.read_parquet(io.BytesIO(raw))
    df[[c for c in COLS if c in df.columns]].to_parquet(path)
    print(y, len(df), "plays saved", flush=True)
    time.sleep(0.5)
