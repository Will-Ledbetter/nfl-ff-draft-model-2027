"""Machine learning evidence for the Methodology tab: every number there comes from this script.

Runs on the same expanding-window backtest as the board (train on seasons before Y, predict season Y, for
Y = 2016..2025) and writes outputs/ml_report.json with:
  models      MAE of baseline / position mean / Ridge / gradient boosting / blend, plus rank quality
  by_position MAE and ranking quality by position
  ablation    MAE as feature families are added one at a time
  importance  permutation importance of each feature family (2021-2025 held-out seasons)
  cutoff      effect of the prior-season games cutoff
  survivorship  how much scoring only healthy players flatters the model
  seasons     per-season MAE, model vs baseline
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features_v2 import build_v2, feature_columns  # noqa: E402
from model import blend_fit_predict, hgb, prep, ridge  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
YEARS = range(2016, 2026)

GROUPS = {
    "Last season's production": ["prev_games", "prev_attempts", "prev_completions", "prev_passing_yards", "prev_passing_tds",
                                 "prev_interceptions", "prev_carries", "prev_rushing_yards", "prev_rushing_tds", "prev_targets",
                                 "prev_receptions", "prev_receiving_yards", "prev_receiving_tds", "prev_fumbles_lost",
                                 "prev_pts_half", "prev_ppg", "prev_full_frac"],
    "Earlier seasons and trend": ["prev2_pts", "prev2_games", "prev2_ppg", "prev3_pts", "pts_2yr_avg", "ppg_trend"],
    "Age and experience": ["age", "exp"],
    "Draft capital": ["draft_number", "undrafted", "early_pick"],
    "Share of team usage": ["prev_target_share", "prev_carry_share", "prev_pass_att_share"],
    "Snaps and injury reports": ["prev_snap_pct", "prev_off_snaps", "prev_inj_out_wks", "prev_inj_q_wks"],
    "Team context": ["prev_team_pass_rate", "prev_team_pts", "prev_team_pf", "prev_team_pa", "prev_team_total_line", "team_changed"],
    "Coach and team style": ["prev_go4", "prev_neutral_pass", "prev_pass_oe", "prev_pace"],
    "Offense and defense efficiency": ["prev_off_epa", "prev_def_epa"],
    "Backfield committee": ["prev_rb_lead_share", "prev_rb_hhi"],
    "QB availability": ["prev_qb1_miss", "prev_qb1_miss3"],
    "Position": ["pos_QB", "pos_RB", "pos_TE", "pos_WR"],
}


def pooled(rows):
    d = pd.DataFrame(rows)
    return float((d.mae * d.n).sum() / d.n.sum())


def rank_quality(te, pred):
    """Mean Spearman within position, and share of the predicted top 12 at a position that finish in the real top 12."""
    d = te.assign(pred=np.asarray(pred))
    sp, hit = [], []
    for _, g in d.groupby("position"):
        if len(g) < 15:
            continue
        sp.append(spearmanr(g.pred, g.target_pts)[0])
        hit.append(len(set(g.nlargest(12, "pred").index) & set(g.nlargest(12, "target_pts").index)) / 12)
    return float(np.mean(sp)), float(np.mean(hit))


def backtest(train, F, models=("baseline", "posmean", "ridge", "hgb", "blend"), healthy_only=False):
    out = {m: [] for m in models}
    rk = {m: [] for m in models}
    for Y in YEARS:
        tr, te = train[train.season < Y], train[train.season == Y]
        if healthy_only:
            te = te[te.target_games >= 13]
        preds = {}
        if "baseline" in models:
            preds["baseline"] = (te.prev_ppg * tr.target_games.mean()).values
        if "posmean" in models:
            preds["posmean"] = te.position.map(tr.groupby("position").target_pts.mean()).values
        r = h = None
        if {"ridge", "blend"} & set(models):
            r = ridge().fit(tr[F], tr.target_pts).predict(te[F]); preds["ridge"] = r
        if {"hgb", "blend"} & set(models):
            h = hgb().fit(tr[F], tr.target_pts).predict(te[F]); preds["hgb"] = h
        if "blend" in models:
            preds["blend"] = (r + h) / 2
        for m in models:
            out[m].append(dict(season=Y, n=len(te), mae=float(np.abs(te.target_pts.values - preds[m]).mean())))
            rk[m].append(rank_quality(te, preds[m]))
    return out, {m: (float(np.mean([a for a, _ in v])), float(np.mean([b for _, b in v]))) for m, v in rk.items()}


def main():
    train = prep(build_v2())
    F = feature_columns(train)
    FS = feature_columns(train, style=True)   # adds the experimental style features
    rep = {"rows": int(len(train)), "features": len(F), "seasons": [YEARS[0], YEARS[-1]]}

    res, rk = backtest(train, F)
    rep["models"] = {m: {"mae": pooled(v), "spearman": rk[m][0], "top12_hit": rk[m][1]} for m, v in res.items()}
    rep["seasons_table"] = [{"season": a["season"], "baseline": a["mae"], "model": b["mae"], "n": a["n"]}
                            for a, b in zip(res["baseline"], res["blend"])]
    print("models", {m: round(v["mae"], 1) for m, v in rep["models"].items()}, flush=True)

    # by position
    bp = {}
    for pos in ["QB", "RB", "WR", "TE"]:
        sub = train[train.position == pos]
        r, k = backtest(sub, F, models=("baseline", "blend"))
        bp[pos] = {"n": int(len(sub)), "baseline": pooled(r["baseline"]), "model": pooled(r["blend"]), "spearman": k["blend"][0]}
    rep["by_position"] = bp

    # additive feature-family ablation
    order = list(GROUPS)
    cols, abl = [], []
    for g in ["Last season's production", "Position"] + [x for x in order if x not in ("Last season's production", "Position")]:
        cols += [c for c in GROUPS[g] if c in FS]
        r, k = backtest(train, cols, models=("blend",))
        abl.append({"added": g, "mae": pooled(r["blend"]), "spearman": k["blend"][0]})
        print("ablation", g, round(abl[-1]["mae"], 2), flush=True)
    rep["ablation"] = abl

    # grouped permutation importance (held-out 2021-2025)
    rng = np.random.default_rng(0)
    imp = {g: [] for g in GROUPS if any(c in F for c in GROUPS[g])}
    for Y in range(2021, 2026):
        tr, te = train[train.season < Y], train[train.season == Y].reset_index(drop=True)
        m1, m2 = ridge().fit(tr[F], tr.target_pts), hgb().fit(tr[F], tr.target_pts)
        base = np.abs(te.target_pts - (m1.predict(te[F]) + m2.predict(te[F])) / 2).mean()
        for g, cs in GROUPS.items():
            cs = [c for c in cs if c in F]
            if not cs:
                continue
            for _ in range(3):
                t2 = te.copy()
                t2[cs] = te[cs].iloc[rng.permutation(len(te))].values       # shuffle the family together
                imp[g].append(np.abs(te.target_pts - (m1.predict(t2[F]) + m2.predict(t2[F])) / 2).mean() - base)
    rep["importance"] = sorted([{"group": g, "delta_mae": float(np.mean(v))} for g, v in imp.items()], key=lambda d: -d["delta_mae"])

    # cutoff experiment
    cut = []
    for c in (0.75, 0.5, 0.35, 0.2):
        t = prep(build_v2(min_prev_frac=c))
        r, _ = backtest(t, feature_columns(t), models=("baseline", "blend"))
        wins = sum(b["mae"] < a["mae"] for a, b in zip(r["baseline"], r["blend"]))
        cut.append({"cutoff": c, "rows": int(len(t)), "baseline": pooled(r["baseline"]), "model": pooled(r["blend"]), "wins": int(wins)})
        print("cutoff", c, flush=True)
    rep["cutoff"] = cut

    # survivorship: score only players who played 13+ games vs everyone
    r_all, _ = backtest(train, F, models=("baseline", "blend"))
    r_h, _ = backtest(train, F, models=("baseline", "blend"), healthy_only=True)
    rep["survivorship"] = {"all": {"baseline": pooled(r_all["baseline"]), "model": pooled(r_all["blend"])},
                           "healthy_only": {"baseline": pooled(r_h["baseline"]), "model": pooled(r_h["blend"])}}
    json.dump(rep, open(f"{ROOT}/outputs/ml_report.json", "w"), indent=1)
    print(json.dumps(rep, indent=1)[:2500])


if __name__ == "__main__":
    main()
