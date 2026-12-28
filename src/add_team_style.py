"""Team style and availability features from nflverse play-by-play plus the player-season table.

Output: data/team_style.parquet (one row per team-season) and outputs/qb_out_effect.json.
Columns (all describe a team's own season; features_v2 joins them as the PRIOR season):
  go4            4th-down aggressiveness: share of fourth-down chances (4 or fewer yards, mid-field, game still close) the team went for
  neutral_pass   pass share on 1st and 2nd down in close games
  pass_oe        pass rate over expected (nflverse model), average per play
  pace           offensive plays per game
  off_epa        expected points added per offensive play
  def_epa        expected points allowed per defensive play (lower = better defense)
  rb_lead_share  lead back's share of the team's RB carries (low = committee)
  rb_hhi         concentration of RB carries (1 = one back, lower = committee)
  qb1_miss       share of the season the team's main QB missed
  qb1_miss3      that QB's average share missed over the last three seasons
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features_v2 import _base, season_games  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIX = {"OAK": "LV", "SD": "LAC", "STL": "LA", "LAR": "LA", "JAC": "JAX", "WSH": "WAS"}


def pbp_style():
    frames = []
    for f in sorted(glob.glob(f"{ROOT}/data/raw/pbp/*.parquet")):
        d = pd.read_parquet(f)
        frames.append(d[d.season_type == "REG"])
    p = pd.concat(frames, ignore_index=True)
    for c in ("posteam", "defteam", "home_team", "away_team"):
        p[c] = p[c].replace(FIX)
    scrim = p[p.play_type.isin(["pass", "run"]) & p.posteam.notna()]

    # fourth-down aggressiveness
    f4 = p[(p.down == 4) & p.play_type.isin(["pass", "run", "punt", "field_goal"]) & p.wp.between(0.2, 0.8)
           & (p.yardline_100 <= 65) & (p.ydstogo <= 4) & p.posteam.notna()]
    go4 = f4.assign(go=f4.play_type.isin(["pass", "run"])).groupby(["posteam", "season"]).go.mean().rename("go4")
    # pass tendency in neutral situations
    neu = scrim[scrim.down.isin([1, 2]) & scrim.wp.between(0.2, 0.8) & (scrim.game_seconds_remaining > 120)]
    neutral = neu.groupby(["posteam", "season"])["pass"].mean().rename("neutral_pass")
    poe = scrim.dropna(subset=["pass_oe"]).groupby(["posteam", "season"]).pass_oe.mean().rename("pass_oe")
    games = scrim.groupby(["posteam", "season"]).game_id.nunique()
    pace = (scrim.groupby(["posteam", "season"]).size() / games).rename("pace")
    off_epa = scrim.groupby(["posteam", "season"]).epa.mean().rename("off_epa")
    def_epa = scrim.groupby(["defteam", "season"]).epa.mean().rename("def_epa")
    def_epa.index = def_epa.index.set_names(["posteam", "season"])
    out = pd.concat([go4, neutral, poe, pace, off_epa, def_epa], axis=1).reset_index().rename(columns={"posteam": "team"})
    return out, p


def qb_out_effect(p):
    """Team scoring in games when the season's main QB did not play (5 or more dropbacks), versus games when he did."""
    db = p[(p.qb_dropback == 1) & p.passer_player_id.notna() & p.posteam.notna()]
    main = db.groupby(["posteam", "season", "passer_player_id"]).size().rename("n").reset_index()
    main = main.sort_values("n").groupby(["posteam", "season"]).tail(1).rename(columns={"passer_player_id": "qb1"})[["posteam", "season", "qb1"]]
    gq = db.groupby(["game_id", "season", "posteam", "passer_player_id"]).size().rename("n").reset_index()
    g = (p.groupby("game_id").agg(season=("season", "first"), home=("home_team", "first"), away=("away_team", "first"),
                                   hs=("total_home_score", "max"), as_=("total_away_score", "max")).reset_index())
    rows = pd.concat([g.assign(posteam=g.home, pts=g.hs, opp=g.as_), g.assign(posteam=g.away, pts=g.as_, opp=g.hs)])[["game_id", "season", "posteam", "pts", "opp"]]
    rows = rows.merge(main, on=["posteam", "season"], how="left")
    played = gq[gq.n >= 5].merge(main, left_on=["posteam", "season", "passer_player_id"], right_on=["posteam", "season", "qb1"])[["game_id", "posteam"]].assign(played=1)
    rows = rows.merge(played, on=["game_id", "posteam"], how="left")
    rows["played"] = rows.played.fillna(0)
    rows = rows[rows.qb1.notna()]
    # compare each team with itself so strong and weak teams are not mixed: points relative to the team's own season average
    rows["rel"] = rows.pts - rows.groupby(["posteam", "season"]).pts.transform("mean")
    res = {"games_with_qb1": int((rows.played == 1).sum()), "games_without_qb1": int((rows.played == 0).sum()),
           "avg_points_with": float(rows[rows.played == 1].pts.mean()), "avg_points_without": float(rows[rows.played == 0].pts.mean())}
    # within-team difference (only teams that had both kinds of games)
    both = rows.groupby(["posteam", "season"]).played.agg(["min", "max"])
    keep = both[(both["min"] == 0) & (both["max"] == 1)].index
    r2 = rows.set_index(["posteam", "season"]).loc[keep].reset_index()
    diff = r2.groupby(["posteam", "season", "played"]).pts.mean().unstack()
    res["team_seasons_compared"] = int(len(diff))
    res["within_team_points_drop"] = float((diff[1] - diff[0]).mean())
    return res


def backfield_and_qb():
    d = _base()
    d = d[d.team_end.notna()]
    rb = d[(d.position == "RB") & (d.carries > 0)]
    g = rb.groupby(["team_end", "season"]).carries
    tot = g.transform("sum")
    sh = (rb.carries / tot)
    rb = rb.assign(sh=sh)
    lead = rb.groupby(["team_end", "season"]).sh.max().rename("rb_lead_share")
    hhi = rb.assign(s2=rb.sh ** 2).groupby(["team_end", "season"]).s2.sum().rename("rb_hhi")
    # main QB = most pass attempts; games missed relative to a full season
    q = d[d.position == "QB"].copy()
    denom = q.groupby("season").games.transform(lambda s: s.quantile(0.9))
    full = q.season.map(season_games)
    q["den"] = np.where(q.season.isin(q[q.complete_season].season.unique()), full, denom)
    q["miss"] = (1 - q.games / q.den).clip(lower=0, upper=1)
    m = q.sort_values("attempts").groupby(["team_end", "season"]).tail(1)[["team_end", "season", "player_id", "miss"]]
    hist = q.set_index(["player_id", "season"]).miss
    def miss3(r):
        vals = [hist.get((r.player_id, r.season - k)) for k in range(3)]
        vals = [v for v in vals if v is not None and not pd.isna(v)]
        return float(np.mean(vals)) if vals else np.nan
    m["qb1_miss3"] = m.apply(miss3, axis=1)
    m = m.rename(columns={"miss": "qb1_miss"}).set_index(["team_end", "season"])[["qb1_miss", "qb1_miss3"]]
    return pd.concat([lead, hhi, m], axis=1).reset_index().rename(columns={"team_end": "team"})


if __name__ == "__main__":
    style, p = pbp_style()
    ts = style.merge(backfield_and_qb(), on=["team", "season"], how="outer")
    ts.to_parquet(f"{ROOT}/data/team_style.parquet")
    print(ts.shape); print(ts.describe().T[["count", "mean", "min", "max"]].round(3))
    eff = qb_out_effect(p)
    json.dump(eff, open(f"{ROOT}/outputs/qb_out_effect.json", "w"), indent=1)
    print(eff)
