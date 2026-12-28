#!/usr/bin/env bash
# Rebuild everything from scratch: downloads data, builds the tables, re-runs the notebooks, writes the draft tool.
# Usage: bash run_pipeline.sh       (needs the virtualenv: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt)
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
NB="$PY -m jupyter nbconvert --to notebook --execute --inplace"

$PY src/fetch_data.py                        # raw downloads (skips what exists)
$NB notebooks/01_data.ipynb                  # 2010-2024 player-seasons from nfl_data_py
$PY src/build_sleeper_seasons.py             # 2025+ player-seasons from Sleeper
$PY src/combine_sources.py                   # one table, one scoring formula
$PY src/add_extras.py                        # snaps, injuries, team scoring (nflverse)
$PY src/add_context.py                       # draft-time team, draft pick
$PY src/fetch_pbp.py                         # play-by-play (for the team-style experiment)
$PY src/add_team_style.py                    # team-style features + QB-out effect
for n in 02_baseline 03_models 04_stronger_model 05_rookies 06_draft_board; do
  $NB notebooks/$n.ipynb
done
$PY src/build_board.py                       # board with floor/ceiling, scoring presets, rookies (overwrites notebook 06 files)
$PY src/ml_report.py                         # numbers for the Methodology tab (several minutes)
$PY src/draft_sim.py                         # simulated drafts: points scored using the model
$PY src/make_draft_html.py                   # outputs/draft_tool.html and docs/index.html
$PY src/make_charts.py                       # docs/*.png for the README
echo "Done. Open docs/index.html"
