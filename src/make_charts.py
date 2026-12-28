"""Make the PNG charts used in the README and the social preview card.

Input : outputs/backtest.csv, outputs/draft_board_2027.csv, outputs/meta.json
Output: docs/backtest.png, docs/top_vor.png, docs/og.png (1200x630 social card)
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT, DOCS = f"{ROOT}/outputs", f"{ROOT}/docs"
os.makedirs(DOCS, exist_ok=True)
COL = {"QB": "#b91c1c", "RB": "#15803d", "WR": "#1d4ed8", "TE": "#7e22ce"}
NAVY, GREY = "#0b3b8c", "#94a3b8"

bt = pd.read_csv(f"{OUT}/backtest.csv")
board = pd.read_csv(f"{OUT}/draft_board_2027.csv")
meta = json.load(open(f"{OUT}/meta.json"))
piv = bt.pivot(index="season", columns="model", values="mae")

# 1. model vs baseline by season
fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
ax.plot(piv.index, piv["baseline"], marker="o", color=GREY, label="Baseline (last year's per-game pace)")
ax.plot(piv.index, piv["blend"], marker="o", color=NAVY, label="Model")
ax.set_xticks(piv.index)
ax.set_ylabel("Average miss (fantasy points per season)")
ax.set_title("Backtest: lower is better. Each season predicted from earlier data only", fontsize=10, loc="left")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(f"{DOCS}/backtest.png")
plt.close(fig)

# 2. top 15 by value over replacement
top = board.sort_values("VOR", ascending=False).head(15).iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 5.2), dpi=150)
ax.barh(top["player_name"], top["VOR"], color=[COL[p] for p in top["position"]])
ax.set_xlabel("Value over replacement (points)")
ax.set_title(f"Top 15 for {meta['target_season']} by value over replacement", fontsize=10, loc="left")
ax.spines[["top", "right"]].set_visible(False)
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COL.values()]
ax.legend(handles, COL.keys(), frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(f"{DOCS}/top_vor.png")
plt.close(fig)

# 2b. simulated drafts: lineup points vs the other teams
sim_path = f"{OUT}/draft_sim.csv"
sim = pd.read_csv(sim_path) if os.path.exists(sim_path) else None
if sim is not None:
    names = ["Model (value over replacement)", "Model (raw points)", "Last year's raw points"]
    s = sim[sim.strategy.isin(names)].groupby("strategy").edge.mean().reindex(names)
    fig, ax = plt.subplots(figsize=(8, 3.4), dpi=150)
    ax.barh(s.index[::-1], s.values[::-1], color=[GREY, "#5b8bd6", NAVY])
    ax.axvline(0, color="#475569", lw=1)
    ax.set_xlabel("Lineup points per season vs the other 11 teams (average of 10 simulated drafts)")
    ax.set_title("Simulated 12-team drafts: the other teams draft by last year's value over replacement", fontsize=9, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{DOCS}/draft_sim.png")
    plt.close(fig)

# 3. social card
fig = plt.figure(figsize=(12, 6.3), dpi=100)
fig.patch.set_facecolor(NAVY)
fig.text(0.06, 0.78, f"{meta['target_season']} Fantasy Football ML Draft Model", color="white", fontsize=36, weight="bold")
fig.text(0.06, 0.68, "Backtested ridge + gradient boosting projections, value over replacement", color="#cfe0ff", fontsize=18)
fig.text(0.06, 0.46, f"Beat a last-year baseline in {meta['wins']} of {meta['seasons_tested']} backtested seasons", color="white", fontsize=20)
if sim is not None:
    e = sim[sim.strategy == "Model (value over replacement)"].edge.mean()
    fig.text(0.06, 0.30, f"Simulated drafts: about {e:.0f} more lineup points a season than the crowd", color="#cfe0ff", fontsize=16)
fig.text(0.06, 0.38, f"Average miss {meta['mae_model']:.0f} pts vs {meta['mae_base']:.0f} for the baseline", color="#cfe0ff", fontsize=16)
fig.text(0.06, 0.08, "Data: nflverse + Sleeper  |  Free and open source", color="#cfe0ff", fontsize=14)
fig.savefig(f"{DOCS}/og.png", facecolor=NAVY)
plt.close(fig)
print("wrote docs/backtest.png, top_vor.png, og.png")
