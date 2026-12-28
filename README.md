# Fantasy Football Draft Model

A machine learning project that projects NFL fantasy football points (half PPR, QB/RB/WR/TE) for the next season and turns those projections into a draft board you can use live.

**Open the draft tool:** `docs/index.html` (one file, works offline, no server needed). If you publish this repo with GitHub Pages, that file is your shareable link.

## The short version

- The model predicts each player's next-season fantasy points from their last two or three seasons, age, draft position, team changes, usage share, snap share and injury history.
- It is tested honestly: for each of the last 10 seasons it predicts using only earlier data. It beats a simple "last year's per-game pace" baseline in 10 of 10 seasons, with an average miss of about 41 points versus 45 for the baseline (see `outputs/meta.json`).
- That is a modest edge, not a crystal ball. Injuries and role changes make fantasy football hard to predict, and the model does not know about news after the data date.
- The draft tool ranks players by value over replacement (VOR), groups them into tiers, warns when a player missed a lot of games last season, and tracks your draft.

- **Decision test:** in simulated 12-team snake drafts for each of the last 10 seasons, a team drafting by this model scored about 298 more lineup points over the season than the other 11 teams, who drafted by last year's value over replacement. It won all 10 seasons. Treat that as an upper bound (see Known limits).

![Backtest](docs/backtest.png)
![Simulated drafts](docs/draft_sim.png)
![Top 15](docs/top_vor.png)

## How the draft tool works

- **Projected points** come from two models averaged together: a regularized linear model (Ridge) and gradient boosting.
- **VOR** is projected points minus the points of a typical free starter at that position (default replacement ranks: QB12, RB30, WR36, TE12 for a 12-team league). You can change these in the tool.
- **Tiers** start where VOR drops 12 or more points inside a position.
- **Games warning:** amber means the player missed time last season (under about 80% of games), red means a small sample (under 50%), so the projection is less reliable.
- **Floor and ceiling:** each projection has a range from models trained for the 20th and 80th percentile of outcomes. In the backtest, 58% of real seasons landed inside it (target 60%).
- **Scoring and league presets:** half PPR, full PPR and standard scoring (a second model predicts receptions), plus 10, 12 and 14 team and superflex replacement levels.
- **Draft assistant:** enter your slot; it tracks the snake order, shows best available and best for your roster need, and which top targets will likely be gone by your next pick.
- **ADP import (optional):** paste ADP from any source you are allowed to use; the tool adds an Edge column (ADP rank minus model rank). No ADP data ships with this repo.
- **Prep and strategy tab:** set teams, your slot, starters, flex and superflex, bench size and scoring, and pick a plan (Balanced, Zero RB, Hero RB, Robust RB, WR first, Early QB, Late QB, Early TE). The Board dims players who do not fit your plan for the current pick. In the backtest no plan beat simply taking the best value over replacement (Robust RB tied it; Zero RB and WR first gave up about 35 lineup points a season), so use a plan to match how you want to play, not to score more.
- **Kickers and defenses (K and DEF) are not modeled.** The model covers QB, RB, WR and TE only. There are no K or DEF rankings; if your league uses them, a setting reminds you to draft them in your last two picks.
- **Rookies:** `src/build_board.py` pulls the nflverse draft class for the target season and adds rookies to the board (labeled, wider range) as soon as that class is published. Until then, see the rookie reference table.
- **Not on the board:** players with under 35% of last season's games are excluded because there is too little data. Check them by hand.
- Rookies are not on the board until after the NFL draft. `outputs/rookie_table.csv` gives expected first-year points by draft pick.
- Draft marks and settings are saved only in your browser (localStorage). Nothing is sent anywhere.

## Machine learning approach

- **Problem:** supervised regression. Predict each player's season total of half-PPR points from the previous seasons, then rank by value over replacement.
- **Models:** Ridge regression and gradient-boosted trees, averaged. Floor and ceiling from gradient boosting with quantile (pinball) loss at the 20th and 80th percentiles. A second model predicts receptions so full PPR and standard scoring work.
- **Features:** 45 inputs in 8 families: last season's production, earlier seasons and trend, age and experience, draft capital, share of team usage, snap and injury-report data, team context, position.
- **Validation:** expanding-window backtest by season (train on earlier seasons, predict the next, 2016 to 2025). Metrics: mean absolute error and rank quality (Spearman, top-12 hit rate).
- **Results:** blend MAE 41.3 vs 45.1 for the baseline, 10 of 10 seasons ahead; 55% of the predicted top 12 at each position finish in the real top 12 (baseline 52%). The 60% floor-to-ceiling range contained 58% of real outcomes.
- **Experiment that did not help:** friends suggested coach boldness, backfield committees, offense and defense strength, and quarterback injuries. I built team-level versions from play-by-play data (`src/fetch_pbp.py`, `src/add_team_style.py`) and tested them in the backtest. None improved accuracy (MAE 41.3 without them, 41.3 to 41.5 with), so they are left out of the model. One fact held up: teams scored about 3.3 fewer points per game when their main quarterback missed the game. Coach boldness is measured per team, not per coach name.
- **Ablations and experiments:** feature families added one at a time, permutation importance, the games-cutoff study, and a survivorship-bias check are in the app's "The model" tab and `outputs/ml_report.json` (built by `src/ml_report.py`).
- **Decision test:** simulated 12-team drafts, see above. See `MODEL_CARD.md` for scope, data, limits and intended use.

## Honest-evaluation rules

- Splits are always by season, never random.
- The target keeps injured seasons (a player must play at least 1 game), so the model is scored on what actually happened.
- Rolling backtest: train on earlier seasons, predict the next one, for each of 2016 to 2025.
- A 35% games cutoff for the prior season was chosen from a backtest of 75%, 50%, 35% and 20% (lower cutoffs kept more good players and still beat the baseline every season).

## Run it yourself

Requires Python 3.9 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
bash run_pipeline.sh          # downloads data, runs the notebooks, builds the tool and charts
open docs/index.html
```

Run the tests with `pip install -r requirements-dev.txt && python -m pytest tests`.

Notebooks, in order: `01_data` (nflverse history), `02_baseline`, `03_models`, `04_stronger_model`, `05_rookies`, `06_draft_board`. Scripts are in `src/`: `build_board.py` writes the board files, `draft_sim.py` runs the simulated drafts.

**Yearly refresh:** after a season finishes, set `LAST_COMPLETE` in `src/combine_sources.py` to that year and rerun `bash run_pipeline.sh`. To show a link preview on LinkedIn, run `python src/make_draft_html.py --site-url https://<user>.github.io/<repo>` so the preview image has an absolute URL.

## Known limits

- The decision test is an upper bound: the other teams use last year's stats as a stand-in for ADP (no free historical ADP), real drafters also use news and context, and the pool only includes players who played the target season.
- No kicker or defense projections (QB, RB, WR and TE only), so leagues that start K and DEF are only partly covered.
- Strategy results use one lineup (1 QB, 2 RB, 2 WR, 1 TE, 1 flex) and ignore news and injuries after the data date.
- Rookie projections run high for late picks, and QB/TE top-5 picks are extrapolations.
- Snap data is missing for 2012, so those features are filled in with typical values.
- Team at the start of the season is missing for some older players.
- 2026 stats are scaled to a full season from the games played so far.

## Data credits

- [nflverse](https://github.com/nflverse/nflverse-data) player stats, rosters, snap counts, injuries, depth charts and schedules, licensed CC-BY 4.0.
- [Sleeper API](https://docs.sleeper.com/) for 2025 and 2026 weekly stats, used for non-commercial purposes within its rate limits.

## Disclaimer

For entertainment and education only. Projections are estimates, not advice or guarantees. Not affiliated with the NFL or any fantasy platform.

## License

Code is MIT licensed (see `LICENSE`). Data remains under its original licenses above.
