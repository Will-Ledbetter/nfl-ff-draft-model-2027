# Model card: fantasy football draft model

**Task.** Predict a player's next-season fantasy points (half PPR) for QB, RB, WR and TE, and rank players by value over replacement for a snake draft.

**Model.** Average of Ridge regression (L2 penalty 10, median imputation, standardized inputs) and gradient-boosted trees (depth 3, learning rate 0.05, 200 rounds, 20 samples per leaf). Floor and ceiling from gradient boosting with quantile loss (20th and 80th percentiles). A parallel receptions model supports full-PPR and standard scoring. Rookies use a separate Ridge model on draft slot, position and age.

**Data.** nflverse (CC-BY 4.0) for 2010 to 2024 stats, rosters, snaps, injuries, schedules and depth charts; Sleeper API for 2025 and 2026 weekly stats (non-commercial use). Scoring is recomputed from components so both sources use one formula. The unfinished 2026 season is scaled to a full year per player (capped at 17 games).

**Evaluation.** Expanding-window backtest by season, 2016 to 2025; never a random split. Injured seasons stay in the test set. Headline numbers are in `outputs/ml_report.json` and the app's "The model" tab; the README summarizes them.

**Intended use.** Pre-draft ranking and planning, for entertainment and education.

**Out of scope.** Weekly start/sit, betting, paid-entry contests, kickers and defenses (not modeled).

**Known limitations.** No knowledge of news after the data date; rookies appear only once the draft class is published; rookie projections run high for late picks; the draft simulation is an upper bound because the simulated opponents use last year's stats rather than real ADP; snap data is missing for 2012; about an 8% lower error than the baseline is a modest edge.

**Reproduce.** `./run_pipeline.sh` (see the README). Tests: `python -m pytest tests`.

## Experiment: coach style, committees, defense and quarterback injuries

Team-level features from play-by-play data (4th-down go rate, pass tendency, pace, expected points added on offense and defense, lead-back carry share, quarterback games missed) were tested in the same expanding-window backtest. None improved accuracy, so the production model excludes them (`STYLE_COLS` in `src/features_v2.py`). Across 322 team seasons, teams scored about 3.3 fewer points per game when their main quarterback missed the game; this is real but not predictable in advance. Coach boldness is a team-level proxy, not coach-specific.
