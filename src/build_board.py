"""Build the draft board and all files the HTML tool reads (source of truth for outputs/).

Adds over notebook 06: receptions model (so full-PPR and standard scoring work), 20th/80th percentile
floor and ceiling, a calibration check of that range, and rookies from the nflverse draft class when it exists.

Output: outputs/draft_board_<year>.csv (+ draft_board_2027.csv name kept for the tool), not_on_board.csv,
rookie_table.csv, replacement_ranks.csv, backtest.csv, meta.json, calibration.json
"""
import json
import os
import sys
import tempfile
import urllib.request

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features_v2 import _base, build_rookies, build_v2, feature_columns  # noqa: E402
from model import blend_fit_predict, hgb, prep  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{ROOT}/outputs"
REPL_RANK = {"QB": 12, "RB": 30, "WR": 36, "TE": 12}
Q_LO, Q_HI = 0.2, 0.8
POS = ["QB", "RB", "WR", "TE"]


def blend_rec(tr, te, F):
    """Receptions model, same blend as points."""
    t = tr.assign(target_pts=tr.target_rec)
    return blend_fit_predict(t, te, F)


def quant(tr, te, F, q):
    return hgb(loss="quantile", quantile=q).fit(tr[F], tr.target_pts).predict(te[F])


def main():
    d = _base()
    d26 = d[d.season == d.season.max()]
    season_label = int(d26.season.iloc[0])
    target = season_label + 1
    train = prep(build_v2())
    board = prep(build_v2(future=target))
    F = feature_columns(train)

    # ---- rolling backtest: points, receptions, and the floor/ceiling range ----
    rows, cov, miss = [], [], []
    for Y in range(2016, 2026):
        tr, te = train[train.season < Y], train[train.season == Y]
        base = te.prev_ppg * tr.target_games.mean()
        p = pd.Series(blend_fit_predict(tr, te, F), index=te.index)
        for nm, pr in [("baseline", base), ("blend", p)]:
            rows.append(dict(season=Y, n=len(te), model=nm, mae=(te.target_pts - pr).abs().mean()))
        lo, hi = quant(tr, te, F, Q_LO), quant(tr, te, F, Q_HI)
        cov.append(((te.target_pts.values >= lo) & (te.target_pts.values <= hi)).mean())
        miss.append(pd.DataFrame({"position": te.position, "ae": (te.target_pts - p).abs()}))
    bt = pd.DataFrame(rows)
    piv = bt.pivot(index="season", columns="model", values="mae")
    typ_miss = pd.concat(miss).groupby("position").ae.median().round(0)
    w = lambda m: float((bt[bt.model == m].mae * bt[bt.model == m].n).sum() / bt[bt.model == m].n.sum())  # noqa: E731
    # receptions accuracy (for the scoring presets)
    rec_err = []
    for Y in range(2016, 2026):
        tr, te = train[train.season < Y], train[train.season == Y]
        rec_err.append(np.abs(te.target_rec - blend_rec(tr, te, F)).mean())
    cal = {"nominal": Q_HI - Q_LO, "actual_coverage": float(np.mean(cov)), "receptions_mae": float(np.mean(rec_err))}
    json.dump(cal, open(f"{OUT}/calibration.json", "w"), indent=1)

    # ---- final fit on all history ----
    board["pred"] = blend_fit_predict(train, board, F).clip(min=0)
    board["pred_rec"] = blend_rec(train, board, F).clip(min=0)
    board["q_lo"] = np.clip(np.minimum(quant(train, board, F, Q_LO), board.pred), 0, None)
    board["q_hi"] = np.maximum(quant(train, board, F, Q_HI), board.pred)
    board["rookie"] = 0
    board["gp"] = board.prev_games_raw

    # ---- rookies: the nflverse draft class for the target season, once it exists ----
    rook_rows = []
    try:
        req = urllib.request.Request("https://github.com/nflverse/nflverse-data/releases/download/draft_picks/draft_picks.parquet",
                                     headers={"User-Agent": "fantasy-draft-model"})
        with tempfile.TemporaryDirectory() as td:
            fp = os.path.join(td, "draft_picks.parquet")
            with open(fp, "wb") as fh:
                fh.write(urllib.request.urlopen(req, timeout=60).read())
            dp = pd.read_parquet(fp)
        dp = dp[(dp.season == int(os.environ.get("DRAFT_CLASS_YEAR", target))) & dp.position.isin(POS)]
    except Exception as e:  # network or schema trouble must not break the board
        print("draft class not loaded:", type(e).__name__)
        dp = pd.DataFrame()
    rk = build_rookies()
    rk = pd.concat([rk, pd.get_dummies(rk.position, prefix="pos").reindex(columns=[f"pos_{p}" for p in POS], fill_value=0)], axis=1)
    PC = [f"pos_{p}" for p in POS]
    for p in PC:
        rk[f"{p}_x_logpick"] = rk[p] * rk.log_pick
    RF = PC + [f"{p}_x_logpick" for p in PC] + ["log_pick", "early_pick", "undrafted", "age"]
    med = rk[RF].median()
    rm = Ridge(alpha=1.0).fit(rk[RF].fillna(med), rk.target_pts)
    resid = float(np.abs(rk.target_pts - rm.predict(rk[RF].fillna(med))).median())

    def rookie_pred(pos, pick, age):
        row = {x: 0.0 for x in RF}
        row.update({f"pos_{pos}": 1.0, f"pos_{pos}_x_logpick": np.log(pick), "log_pick": np.log(pick),
                    "early_pick": float(pick <= 64), "age": age})
        return float(max(rm.predict(pd.DataFrame([row])[RF])[0], 0))

    for _, r in dp.iterrows():
        pick = float(r["pick"])
        pr = rookie_pred(r.position, pick, float(r.age) if pd.notna(r.age) else 22.0)
        rook_rows.append(dict(player_name=r.pfr_player_name, position=r.position, age=r.age, pred=pr, pred_rec=0.0,
                              q_lo=max(pr - 1.5 * resid, 0), q_hi=pr + 1.5 * resid, rookie=1, gp=np.nan, pick=pick))
    if rook_rows:
        rr = pd.DataFrame(rook_rows)
        # rookies have no 2026 receptions model input; approximate with the position's share of points from receptions
        share = (d[d.season < season_label].groupby("position").apply(lambda g: g.receptions.sum() / g.pts_half.sum())).to_dict()
        rr["pred_rec"] = rr.pred * rr.position.map(share).fillna(0)
        board = pd.concat([board, rr], ignore_index=True)
    print(len(rook_rows), "rookies added from the", target, "draft class")

    # ---- value over replacement (half PPR, default league) ----
    repl = {pos: board[board.position == pos].pred.sort_values(ascending=False).iloc[min(r, (board.position == pos).sum()) - 1]
            for pos, r in REPL_RANK.items()}
    board["VOR"] = board.pred - board.position.map(repl)
    board = board.sort_values("VOR", ascending=False).reset_index(drop=True)
    board.index += 1
    cols = ["player_name", "position", "age", "gp", "rookie", "pred", "pred_rec", "q_lo", "q_hi", "VOR"]
    os.makedirs(OUT, exist_ok=True)
    board[cols].round(1).to_csv(f"{OUT}/draft_board_2027.csv", index_label="rank")

    # ---- reference tables ----
    d26p = d26[d26.position.isin(POS)]
    missing = d26p[~d26p.player_id.isin(board.player_id.dropna())].nlargest(12, "pts_half")
    missing[["player_name", "position", "games", "pts_half", "ppg"]].round(1).to_csv(f"{OUT}/not_on_board.csv", index=False)
    grid = [dict(position=p, pick=k, pts=round(rookie_pred(p, k, 22.0))) for p in POS for k in [5, 20, 40, 80, 150]]
    pd.DataFrame(grid).to_csv(f"{OUT}/rookie_table.csv", index=False)
    pd.DataFrame([{"position": k, "rank": v} for k, v in REPL_RANK.items()]).to_csv(f"{OUT}/replacement_ranks.csv", index=False)
    meta = {"season_label": season_label, "target_season": target, "games_possible": float(d26.games.quantile(0.9)),
            "weeks_played": int(d26.games.max()), "mae_model": w("blend"), "mae_base": w("baseline"),
            "wins": int((piv.blend < piv.baseline).sum()), "seasons_tested": int(len(piv)), "rookies": len(rook_rows),
            "range_coverage": cal["actual_coverage"]}
    json.dump(meta, open(f"{OUT}/meta.json", "w"))
    bt.to_csv(f"{OUT}/backtest.csv", index=False)
    print(meta, cal, typ_miss.to_dict())


if __name__ == "__main__":
    main()
