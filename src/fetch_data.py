"""Download every raw input the pipeline needs. Safe to re-run: files that already exist are skipped.

Sources (both free; credit them when you share results):
  nflverse  roster files (CC-BY-4.0)    https://github.com/nflverse/nflverse-data
  Sleeper   public API (non-commercial) https://docs.sleeper.com/  (we make ~45 calls total, well under its limit)

Output: data/raw/rosters/roster_<season>.parquet, data/raw/sleeper_players.json, data/raw/weekly/<season>_<week>.json
(2010-2024 player stats come from the nfl_data_py package in notebook 01; the extra nflverse files are downloaded by
add_extras.py and add_context.py.)
"""
import json
import os
import time
import urllib.request

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEASONS_SLEEPER = {2025: range(1, 19), 2026: range(1, 19)}   # seasons not covered by nfl_data_py; extend each year
ROSTER_URL = "https://github.com/nflverse/nflverse-data/releases/download/rosters/roster_{y}.parquet"
SLEEPER = "https://api.sleeper.app/v1"


def get_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "fantasy-draft-model (personal learning project)"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def main():
    os.makedirs(f"{ROOT}/data/raw/rosters", exist_ok=True)
    os.makedirs(f"{ROOT}/data/raw/weekly", exist_ok=True)
    for y in range(2010, 2027):
        path = f"{ROOT}/data/raw/rosters/roster_{y}.parquet"
        if not os.path.exists(path):
            pd.read_parquet(ROSTER_URL.format(y=y)).to_parquet(path)
            print("downloaded roster", y)
    path = f"{ROOT}/data/raw/sleeper_players.json"
    if not os.path.exists(path):
        json.dump(get_json(f"{SLEEPER}/players/nfl"), open(path, "w"))   # one large call; Sleeper asks for at most 1 a day
        print("downloaded Sleeper players")
    for y, weeks in SEASONS_SLEEPER.items():
        for w in weeks:
            path = f"{ROOT}/data/raw/weekly/{y}_{w}.json"
            if os.path.exists(path):
                continue
            data = get_json(f"{SLEEPER}/stats/nfl/regular/{y}/{w}")
            if data:                                                       # weeks not played yet come back empty
                json.dump(data, open(path, "w"))
                print("downloaded weekly stats", y, w)
            time.sleep(0.5)


if __name__ == "__main__":
    main()
