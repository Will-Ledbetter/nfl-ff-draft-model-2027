"""Version 2 modeling table: richer features, and a target that keeps injured seasons.

Row = a player who has a prior-season line with >= min_prev_frac of that season's games and who played
at least min_target_games in the target season N. Targets: ppg (points per game), games, total points.
Nothing from season N is used as a feature except team_start (the roster team in week 0/1 of N, known
at draft time; NaN if the player was not yet on a roster) and draft_number/entry_year (fixed facts). Team-level usage uses the PRIOR season.

Still excluded: players with no stat line at all in N (retired, out all year), so scores stay a little
optimistic, and rookies (no prior season; see the rookie model).
"""
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATS = ["games", "attempts", "completions", "passing_yards", "passing_tds", "interceptions", "carries",
         "rushing_yards", "rushing_tds", "targets", "receptions", "receiving_yards", "receiving_tds",
         "fumbles_lost", "pts_half"]
# Old or alternate team codes in the player data. Without this, ARZ/BLT/CLV/HST/SL never matched the team tables
# (2010-2015), so those players had no team context and were always flagged as having changed teams.
TEAM_FIX = {"ARZ": "ARI", "BLT": "BAL", "CLV": "CLE", "HST": "HOU", "SL": "LA", "OAK": "LV", "SD": "LAC", "STL": "LA",
            "LAR": "LA", "JAC": "JAX", "WSH": "WAS"}
UNDRAFTED_PICK = 260
# A player needs this share of the prior season's games to be a row. Backtested at 0.75/0.5/0.35/0.2 (notebook 04 text):
# 0.35 keeps the model ahead of the baseline in all 10 test seasons and covers players coming back from injury.
MIN_PREV_FRAC = 0.35


def season_games(season):
    return 16 if season < 2021 else 17


def _base():
    d = pd.read_parquet(f"{ROOT}/data/player_seasons_all.parquet")
    c = pd.read_parquet(f"{ROOT}/data/context.parquet")
    d = d.merge(c, on=["player_id", "season"], how="left")
    d = d.sort_values(["player_id", "season"]).reset_index(drop=True)
    d["team_end"] = d.team_end.replace(TEAM_FIX)
    d["team_start"] = d.team_start.replace(TEAM_FIX)
    d["ppg"] = d.pts_half / d.games.clip(lower=1)
    d["games_raw"] = d.games          # real games played, never scaled (used only for the board warning)
    d["full_frac"] = d.games / d.season.map(season_games)
    # team-season totals (QB/RB/WR/TE only, which cover nearly all offensive volume)
    tt = d.groupby(["team_end", "season"]).agg(team_pass_att=("attempts", "sum"), team_carries=("carries", "sum"),
                                              team_targets=("targets", "sum"), team_pts=("pts_half", "sum")).reset_index()
    d = d.merge(tt, on=["team_end", "season"], how="left")
    d["target_share"] = d.targets / d.team_targets.replace(0, np.nan)
    d["carry_share"] = d.carries / d.team_carries.replace(0, np.nan)
    d["pass_att_share"] = d.attempts / d.team_pass_att.replace(0, np.nan)
    d["team_pass_rate"] = d.team_pass_att / (d.team_pass_att + d.team_carries).replace(0, np.nan)
    return d


def _scale_partial(d, season):
    """Treat an unfinished season as a full one for drafting: scale counting stats (and games) by 17 / games a
    healthy player has played so far (90th percentile). Rates (points per game, shares) are unchanged. An approximation, used only to
    build the forward-looking draft board."""
    mask = d.season == season
    # a fully healthy player has played ~15 games by now (one bye), so use the 90th percentile of games played,
    # not the maximum (a traded player can show 16)
    k = season_games(season) / d.loc[mask, "games"].quantile(0.9)
    cols = [c for c in STATS if c in d.columns]
    # per-player factor, capped so nobody is scaled past a full season (a traded player can show 16 games)
    kk = np.minimum(k, season_games(season) / d.loc[mask, "games"].clip(lower=1))
    d.loc[mask, cols] = d.loc[mask, cols].mul(kk, axis=0)
    d.loc[mask, "full_frac"] = d.loc[mask, "games"] / season_games(season)
    return d, k


def build_v2(min_prev_frac=MIN_PREV_FRAC, min_target_games=1, future=None):
    """future=None: the training table (complete seasons only). future=Y: one row per player who has a season
    Y-1 line, with the target columns left empty, for predicting season Y (e.g. future=2027 uses the unfinished
    2026 season, scaled to a full year)."""
    d = _base()
    k_partial = 1.0
    if future:
        d, k_partial = _scale_partial(d, future - 1)
    keep = STATS + ["ppg", "full_frac", "games_raw", "target_share", "carry_share", "pass_att_share", "team_pass_rate",
                    "team_pts", "team_end", "position", "age", "years_exp"]
    p1 = d[["player_id", "season"] + keep].copy()
    p1["season"] += 1
    p1 = p1.rename(columns={c: f"prev_{c}" for c in keep})
    p2 = d[["player_id", "season", "pts_half", "games", "ppg"]].copy()
    p2["season"] += 2
    p2 = p2.rename(columns={"pts_half": "prev2_pts", "games": "prev2_games", "ppg": "prev2_ppg"})
    p3 = d[["player_id", "season", "pts_half"]].copy()
    p3["season"] += 3
    p3 = p3.rename(columns={"pts_half": "prev3_pts"})

    if future:
        last = d[d.season == future - 1].drop_duplicates("player_id")
        t = last[["player_id", "player_name", "draft_number", "entry_year"]].assign(
            season=future, team_start=np.nan, target_games=np.nan, target_ppg=np.nan, target_pts=np.nan, target_rec=np.nan)
    else:
        t = d[d.complete_season & (d.games >= min_target_games)][
            ["player_id", "season", "player_name", "team_start", "draft_number", "entry_year", "games", "ppg", "pts_half", "receptions"]]
        t = t.rename(columns={"games": "target_games", "ppg": "target_ppg", "pts_half": "target_pts", "receptions": "target_rec"})
    m = t.merge(p1, on=["player_id", "season"], how="inner")
    m = m[m.prev_full_frac >= min_prev_frac]
    m = m.merge(p2, on=["player_id", "season"], how="left").merge(p3, on=["player_id", "season"], how="left")

    # free extras from nflverse, PRIOR season only: snap share, injury-report weeks, team scoring environment
    ex = pd.read_parquet(f"{ROOT}/data/extras.parquet")
    ex["season"] += 1
    ex = ex.rename(columns={c: f"prev_{c}" for c in ("snap_pct", "off_snaps", "inj_out_wks", "inj_q_wks")})
    m = m.merge(ex, on=["player_id", "season"], how="left")
    if future:   # snaps and injury weeks from the unfinished season, scaled like the other counting stats
        for c in ("prev_off_snaps", "prev_inj_out_wks", "prev_inj_q_wks"):
            m[c] = m[c] * k_partial
    te = pd.read_parquet(f"{ROOT}/data/team_env.parquet")
    te["season"] += 1
    te = te.rename(columns={"team": "prev_team_end", "team_pf": "prev_team_pf", "team_pa": "prev_team_pa",
                            "team_total_line": "prev_team_total_line"})
    m = m.merge(te, on=["prev_team_end", "season"], how="left")

    # team style, prior season: coach/team tendencies, efficiency, backfield committee, QB availability (src/add_team_style.py)
    if os.path.exists(f"{ROOT}/data/team_style.parquet"):
        st = pd.read_parquet(f"{ROOT}/data/team_style.parquet")
        st["season"] += 1
        st = st.rename(columns={"team": "prev_team_end", **{c: f"prev_{c}" for c in st.columns if c not in ("team", "season")}})
        m = m.merge(st, on=["prev_team_end", "season"], how="left")
    m["position"] = m.prev_position
    m["age"] = m.prev_age + 1
    m["exp"] = m.prev_years_exp + 1
    m["pts_2yr_avg"] = m[["prev_pts_half", "prev2_pts"]].mean(axis=1)
    m["ppg_trend"] = m.prev_ppg - m.prev2_ppg
    m["team_changed"] = np.where(m.team_start.isna(), np.nan, (m.team_start != m.prev_team_end).astype(float))
    m["undrafted"] = m.draft_number.isna().astype(int)
    m["draft_number"] = m.draft_number.fillna(UNDRAFTED_PICK)
    m["early_pick"] = (m.draft_number <= 64).astype(int)
    m = m.reset_index(drop=True)
    return m


# Coach/team-style features tested in an experiment (see ml_report.py). They did not improve the
# backtest, so the production model leaves them out unless style=True.
STYLE_COLS = ["prev_go4", "prev_neutral_pass", "prev_pass_oe", "prev_pace", "prev_off_epa", "prev_def_epa",
              "prev_rb_lead_share", "prev_rb_hhi", "prev_qb1_miss", "prev_qb1_miss3"]


def feature_columns(m, style=False):
    skip = {"prev_position", "prev_team_end", "prev_age", "prev_years_exp", "team_start", "entry_year", "prev_games_raw"}
    if not style:
        skip = skip | set(STYLE_COLS)
    num = [c for c in m.columns if (c.startswith("prev") and c not in skip)
           or c in ("age", "exp", "pts_2yr_avg", "ppg_trend", "team_changed", "undrafted", "draft_number", "early_pick")]
    return num + [c for c in m.columns if c.startswith("pos_")]


def build_rookies(min_games=1):
    """Rookie table: players in their first NFL season (entry_year == season, or years_exp == 0 when entry_year
    is missing). Only draft-time facts are used: position, draft pick, age, and the rookie's team start."""
    d = _base()
    rk = d[d.complete_season & (d.games >= min_games) & ((d.entry_year == d.season) | (d.years_exp == 0))].copy()
    rk["undrafted"] = rk.draft_number.isna().astype(int)
    rk["draft_number"] = rk.draft_number.fillna(UNDRAFTED_PICK)
    rk["early_pick"] = (rk.draft_number <= 64).astype(int)
    rk["log_pick"] = np.log(rk.draft_number)
    rk = rk.rename(columns={"games": "target_games", "ppg": "target_ppg", "pts_half": "target_pts"})
    return rk[["player_id", "player_name", "season", "position", "age", "draft_number", "undrafted", "early_pick",
               "log_pick", "target_games", "target_ppg", "target_pts"]].reset_index(drop=True)
