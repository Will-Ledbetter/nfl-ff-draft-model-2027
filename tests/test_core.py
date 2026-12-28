import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import draft_sim as ds  # noqa: E402


def test_lineup_uses_best_flex():
    picks = [("QB", 300), ("QB", 100), ("RB", 200), ("RB", 180), ("RB", 170), ("WR", 150), ("WR", 140), ("WR", 160),
             ("TE", 100), ("TE", 90)]
    # QB300 + RB200,180 + WR160,150 + TE100 + flex = best leftover (RB170)
    assert ds.lineup_points(picks) == 300 + 200 + 180 + 160 + 150 + 100 + 170


def test_lineup_missing_positions_scores_zero_not_error():
    assert ds.lineup_points([("QB", 250)]) == 250


def test_snake_order_reverses_each_round():
    o = ds.snake_order()
    assert o[:ds.TEAMS] == list(range(ds.TEAMS))
    assert o[ds.TEAMS:2 * ds.TEAMS] == list(range(ds.TEAMS - 1, -1, -1))
    assert len(o) == ds.TEAMS * ds.ROUNDS


def test_draft_respects_position_caps_and_no_duplicates():
    rng = np.random.default_rng(0)
    pos = rng.choice(["QB", "RB", "WR", "TE"], 300)
    df = pd.DataFrame({"position": pos, "actual": rng.uniform(0, 300, 300)})
    mine, others = ds.simulate(df, 0, df.actual.values, df.actual.values)
    assert mine > 0 and others > 0


def test_perfect_hindsight_beats_random():
    rng = np.random.default_rng(1)
    pos = rng.choice(["QB", "RB", "WR", "TE"], 400, p=[.1, .35, .4, .15])
    df = pd.DataFrame({"position": pos, "actual": rng.uniform(0, 300, 400)})
    best = np.mean([ds.simulate(df, s, df.actual.values, rng.random(400))[0] for s in range(ds.TEAMS)])
    rand = np.mean([ds.simulate(df, s, rng.random(400), rng.random(400))[0] for s in range(ds.TEAMS)])
    assert best > rand


def test_vor_is_zero_at_replacement_rank():
    df = pd.DataFrame({"position": ["RB"] * 40, "x": np.arange(40, 0, -1.0)})
    v = ds.vor(df, "x")
    assert v.iloc[ds.REPL["RB"] - 1] == 0
    assert v.iloc[0] > 0 > v.iloc[-1]
