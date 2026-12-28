"""Decision backtest: if you drafted with this model, how many points would your team score?

For each season 2016-2025 (model trained only on earlier seasons) we simulate a 12-team snake draft.
Your team uses one strategy; the other 11 teams all draft by last season's value over replacement (a stand-in
for ADP, since we have no historical ADP; it is a deliberately sensible crowd, not a naive one). Starting lineup: 1 QB, 2 RB, 2 WR, 1 TE, 1 FLEX (RB/WR/TE), scored
with ACTUAL points. Your team is tried in every draft slot and averaged.

Output: outputs/draft_sim.csv, outputs/draft_sim_summary.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features_v2 import build_v2, feature_columns  # noqa: E402
from model import blend_fit_predict, prep  # noqa: E402
from strategies import STRATEGIES, allowed_for  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEAMS, ROUNDS = 12, 15
CAPS = {"QB": 2, "RB": 6, "WR": 6, "TE": 2}
REPL = {"QB": 12, "RB": 30, "WR": 36, "TE": 12}


def lineup_points(picks):
    """picks: list of (position, actual_points). Best lineup for 1QB 2RB 2WR 1TE 1FLEX."""
    by = {p: sorted([x for q, x in picks if q == p], reverse=True) for p in CAPS}
    need = {"QB": 1, "RB": 2, "WR": 2, "TE": 1}
    total, rest = 0.0, []
    for p, n in need.items():
        total += sum(by[p][:n])
        if p != "QB":
            rest += by[p][n:]
    return total + (max(rest) if rest else 0.0)


def snake_order():
    order = []
    for r in range(ROUNDS):
        order += list(range(TEAMS)) if r % 2 == 0 else list(range(TEAMS - 1, -1, -1))
    return order


def simulate(df, my_slot, my_rank, opp_rank, rules=None):
    """df has position, actual. my_rank/opp_rank are arrays (higher = drafted earlier)."""
    avail = np.ones(len(df), bool)
    counts = [{p: 0 for p in CAPS} for _ in range(TEAMS)]
    picks = [[] for _ in range(TEAMS)]
    pos, act = df.position.values, df.actual.values
    my_order, opp_order = np.argsort(-my_rank), np.argsort(-opp_rank)
    for team in snake_order():
        order = my_order if team == my_slot else opp_order
        ok = allowed_for(rules, len(picks[team]), counts[team]) if (rules and team == my_slot) else None
        for i in order:
            if avail[i] and counts[team][pos[i]] < CAPS[pos[i]] and (ok is None or pos[i] in ok):
                avail[i] = False
                counts[team][pos[i]] += 1
                picks[team].append((pos[i], act[i]))
                break
    return lineup_points(picks[my_slot]), np.mean([lineup_points(picks[t]) for t in range(TEAMS) if t != my_slot])


def vor(df, col):
    out = pd.Series(0.0, index=df.index)
    for p, r in REPL.items():
        s = df.loc[df.position == p, col].sort_values(ascending=False)
        if s.empty:
            continue
        lvl = s.iloc[min(r, len(s)) - 1]
        out[df.position == p] = df.loc[df.position == p, col] - lvl
    return out


def run_strategies(train, F):
    """Each strategy picks by value over replacement inside its position rules; others draft by last year's VOR."""
    rows = []
    for Y in range(2016, 2026):
        tr, te = train[train.season < Y], train[train.season == Y].copy()
        te["pred"] = blend_fit_predict(tr, te, F)
        d = pd.DataFrame({"position": te.position.values, "actual": te.target_pts.values, "pred": te.pred.values,
                          "last": te.prev_pts_half.values}).reset_index(drop=True)
        d["pred_vor"] = vor(d, "pred")
        opp = vor(d, "last").values
        for sid, st in STRATEGIES.items():
            res = [simulate(d, s, d.pred_vor.values, opp, st["rules"]) for s in range(TEAMS)]
            rows.append(dict(season=Y, strategy=sid, my_points=np.mean([r[0] for r in res]), others=np.mean([r[1] for r in res])))
        print("strategies", Y, flush=True)
    out = pd.DataFrame(rows)
    out["edge"] = out.my_points - out.others
    out.to_csv(f"{ROOT}/outputs/strategy_sim.csv", index=False)
    bal = out[out.strategy == "balanced"].set_index("season").my_points
    summ = {}
    for sid, g in out.groupby("strategy"):
        g = g.set_index("season")
        summ[sid] = {"edge": round(float(g.edge.mean()), 1), "vs_balanced": round(float((g.my_points - bal).mean()), 1),
                     "seasons_beating_balanced": int((g.my_points > bal).sum())}
    json.dump(summ, open(f"{ROOT}/outputs/strategy_sim_summary.json", "w"), indent=1)
    print(pd.DataFrame(summ).T)


def main():
    train = prep(build_v2())
    F = feature_columns(train)
    rows = []
    for Y in range(2016, 2026):
        tr, te = train[train.season < Y], train[train.season == Y].copy()
        te["pred"] = blend_fit_predict(tr, te, F)
        d = pd.DataFrame({"position": te.position.values, "actual": te.target_pts.values, "pred": te.pred.values,
                          "last": te.prev_pts_half.values}).reset_index(drop=True)
        d["pred_vor"] = vor(d, "pred")
        d["last_vor"] = vor(d, "last")
        strategies = {"Model (value over replacement)": d.pred_vor.values, "Model (raw points)": d.pred.values,
                      "Last year's VOR (the crowd)": d.last_vor.values, "Last year's raw points": d["last"].values,
                      "Perfect hindsight": d.actual.values}
        opp = d.last_vor.values
        for name, rk in strategies.items():
            res = [simulate(d, s, rk, opp) for s in range(TEAMS)]
            rows.append(dict(season=Y, strategy=name, my_points=np.mean([r[0] for r in res]),
                             others=np.mean([r[1] for r in res])))
        print(Y, "done", flush=True)
    out = pd.DataFrame(rows)
    out["edge"] = out.my_points - out.others
    os.makedirs(f"{ROOT}/outputs", exist_ok=True)
    out.to_csv(f"{ROOT}/outputs/draft_sim.csv", index=False)
    summ = out.groupby("strategy").agg(my_points=("my_points", "mean"), others=("others", "mean"), edge=("edge", "mean"))
    last = out[out.strategy == "Last year's VOR (the crowd)"].set_index("season").my_points
    mv = out[out.strategy == "Model (value over replacement)"].set_index("season").my_points
    summ_d = summ.round(1).to_dict("index")
    summ_d["_model_beats_lastyear_seasons"] = int((mv > last).sum())
    json.dump(summ_d, open(f"{ROOT}/outputs/draft_sim_summary.json", "w"), indent=1)
    run_strategies(train, F)
    print(summ.round(1)); print("model VOR > last-year strategy in", int((mv > last).sum()), "of", len(mv), "seasons")


if __name__ == "__main__":
    main()
