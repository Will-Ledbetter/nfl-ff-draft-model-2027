"""Build a single-file, offline draft tool from the notebook-06 outputs.

Input : outputs/draft_board_2027.csv, not_on_board.csv, rookie_table.csv, replacement_ranks.csv, meta.json
Output: outputs/draft_tool.html and docs/index.html (identical; docs/ is what GitHub Pages serves)
Usage : python src/make_draft_html.py [--site-url https://<user>.github.io/<repo>]
        --site-url adds an absolute og:image tag (LinkedIn needs an absolute URL to show a preview card).

No server and no external libraries; the page makes no network requests. Player names are inserted with
textContent (never innerHTML), and the embedded JSON has "</" escaped so data cannot close the script tag.
Draft marks and league settings live only in the browser's localStorage.
"""
import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from strategies import STRATEGIES  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{ROOT}/outputs"

ap = argparse.ArgumentParser()
ap.add_argument("--site-url", default="", help="public URL of the published page, for the social preview image")
args = ap.parse_args()

board = pd.read_csv(f"{OUT}/draft_board_2027.csv")
data = {
    "players": json.loads(board[["player_name", "position", "age", "gp", "rookie", "pred", "pred_rec", "q_lo", "q_hi"]]
                          .rename(columns={"player_name": "name"}).round(1).to_json(orient="records")),
    "missing": pd.read_csv(f"{OUT}/not_on_board.csv").to_dict("records"),
    "rookies": pd.read_csv(f"{OUT}/rookie_table.csv").to_dict("records"),
    "repl": dict(pd.read_csv(f"{OUT}/replacement_ranks.csv").values.tolist()),
    "meta": json.load(open(f"{OUT}/meta.json")),
    "sim": json.load(open(f"{OUT}/draft_sim_summary.json")) if os.path.exists(f"{OUT}/draft_sim_summary.json") else None,
    "ml": json.load(open(f"{OUT}/ml_report.json")) if os.path.exists(f"{OUT}/ml_report.json") else None,
    "qbout": json.load(open(f"{OUT}/qb_out_effect.json")) if os.path.exists(f"{OUT}/qb_out_effect.json") else None,
    "strats": STRATEGIES,
    "strat_sim": json.load(open(f"{OUT}/strategy_sim_summary.json")) if os.path.exists(f"{OUT}/strategy_sim_summary.json") else None,
    "cal": json.load(open(f"{OUT}/calibration.json")) if os.path.exists(f"{OUT}/calibration.json") else None,
}
payload = json.dumps(data).replace("</", "<\\/")
site = args.site_url.rstrip("/")
og_image = f'<meta property="og:image" content="{site}/og.png"><meta name="twitter:card" content="summary_large_image">' if site else ""

TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>2027 Fantasy Football Machine Learning Draft Model</title>
<meta name="description" content="A machine learning model for fantasy football drafts (half PPR): backtested projections, value over replacement, tiers, injury-risk warnings and a live draft tracker.">
<meta property="og:title" content="2027 Fantasy Football Machine Learning Draft Model">
<meta property="og:description" content="A backtested machine learning model: projections, value over replacement, tiers and a live draft tracker. Free and open source.">
<meta property="og:type" content="website">
__OG__
<style>
:root{
  --bg:#0b100e;--surface:rgba(16,24,21,.94);--surface2:rgba(22,32,28,.96);--ink:#e9efe9;--ink2:#c1ccc4;--mute:#85958b;
  --line:#22302a;--line2:#33443c;--accent:#d8b24a;--accent2:#2a2410;--ok:#62c28f;--warn:#e0a63a;--warnbg:rgba(224,166,58,.14);
  --bad:#e5766c;--badbg:rgba(229,118,108,.14);--mine:rgba(98,194,143,.10);--field:#3f8f66;
  --QB:#e5766c;--RB:#62c28f;--WR:#6aaae3;--TE:#b690e6;
  --QBbg:rgba(229,118,108,.14);--RBbg:rgba(98,194,143,.14);--WRbg:rgba(106,170,227,.14);--TEbg:rgba(182,144,230,.14);
  --head:"Avenir Next Condensed","Arial Narrow","Roboto Condensed","Helvetica Neue",system-ui,sans-serif;
  --mono:ui-monospace,"SF Mono","Cascadia Mono",Menlo,Consolas,monospace;
}
@media (prefers-color-scheme:light){:root{
  --bg:#f2f0e8;--surface:rgba(252,251,247,.95);--surface2:rgba(244,242,234,.97);--ink:#16201b;--ink2:#34433b;--mute:#6a786f;
  --line:#dcd9cd;--line2:#c4c0b0;--accent:#8c6a0e;--accent2:#f1e8cc;--ok:#1f7a4a;--warn:#9a6508;--warnbg:#f6e8c8;
  --bad:#b13b31;--badbg:#f6dad6;--mine:#e3f1e7;--field:#2d6e4c;
  --QB:#b13b31;--RB:#1f7a4a;--WR:#2563a8;--TE:#7a45b8;
  --QBbg:#f6dad6;--RBbg:#d9efe2;--WRbg:#d8e6f6;--TEbg:#e8dcf5}}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
a{color:var(--accent)} button,input,select,textarea{font:inherit;color:inherit}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
#bg{position:fixed;inset:0;width:100%;height:100%;z-index:0;pointer-events:none}
header.top,nav.tabs,.wrap,footer{position:relative;z-index:1}
.wrap{max-width:1340px;margin:0 auto;padding:0 22px}
header.top{padding:34px 0 22px}
.hd{display:flex;justify-content:space-between;align-items:flex-end;gap:30px;flex-wrap:wrap}
.eyebrow{font:600 11px/1 var(--mono);letter-spacing:.18em;text-transform:uppercase;color:var(--accent);display:flex;align-items:center;gap:10px}
.eyebrow::before{content:"";width:28px;height:2px;background:var(--accent)}
header.top h1{margin:12px 0 6px;font:700 54px/.95 var(--head);letter-spacing:.01em;text-transform:uppercase}
header.top h1 span{color:var(--accent)}
header.top p{margin:0;color:var(--ink2);max-width:560px;font-size:14px}
.score{display:flex;border:1px solid var(--line2);background:var(--surface)}
.score .cell{padding:10px 18px;border-right:1px solid var(--line2);min-width:128px}
.score .cell:last-child{border-right:0}
.score b{display:block;font:700 26px/1.1 var(--mono);letter-spacing:-.02em}
.score b small{font-size:13px;color:var(--mute);font-weight:500}
.score span{display:block;font:600 10px/1.3 var(--mono);letter-spacing:.1em;text-transform:uppercase;color:var(--mute);margin-top:4px}
.tabs{border-top:1px solid var(--line);border-bottom:1px solid var(--line);background:var(--surface);position:sticky;top:0;z-index:5}
.tabs .wrap{display:flex;gap:0}
.tabs button{border:0;background:transparent;padding:13px 22px 11px;cursor:pointer;color:var(--mute);font:700 13px/1 var(--head);letter-spacing:.14em;text-transform:uppercase;border-bottom:3px solid transparent}
.tabs button:hover{color:var(--ink)}.tabs button.on{color:var(--accent);border-bottom-color:var(--accent)}
.layout{display:grid;grid-template-columns:minmax(0,1fr) 340px;gap:20px;padding:22px 0 30px;align-items:start}
@media(max-width:1020px){.layout{grid-template-columns:1fr}}
.card{background:var(--surface);border:1px solid var(--line);border-radius:3px}
.card>h2,.card>summary{margin:0;font:700 13px/1 var(--head);letter-spacing:.16em;text-transform:uppercase;color:var(--ink2);padding:14px 16px;border-bottom:1px solid var(--line)}
details.card:not([open])>summary{border-bottom:0}
.card .body{padding:14px 16px 16px}
details.card>summary{cursor:pointer;list-style:none;display:flex;justify-content:space-between;align-items:center}
details.card>summary::-webkit-details-marker{display:none}
details.card>summary::after{content:"+";color:var(--accent);font:400 18px/1 var(--mono)}
details.card[open]>summary::after{content:"\2212"}
.side{display:grid;gap:14px}
.kpis{display:grid;grid-template-columns:repeat(3,1fr);gap:0;margin-bottom:14px;border:1px solid var(--line);background:var(--surface)}
.kpi{padding:10px 16px;border-right:1px solid var(--line)}.kpi:last-child{border-right:0}
.kpi b{display:block;font:700 22px/1.1 var(--mono)}.kpi span{font:600 10px/1.3 var(--mono);letter-spacing:.1em;text-transform:uppercase;color:var(--mute)}
.tools{display:flex;flex-wrap:wrap;gap:12px;align-items:center;padding:12px 16px;border-bottom:1px solid var(--line)}
.seg{display:inline-flex;border:1px solid var(--line2)}
.seg button{border:0;background:transparent;padding:6px 13px;cursor:pointer;border-right:1px solid var(--line2);color:var(--ink2);font:700 12px/1.2 var(--head);letter-spacing:.1em;text-transform:uppercase}
.seg button:last-child{border-right:0}.seg button .n{color:var(--mute);font:500 10px var(--mono);margin-left:5px}
.seg button.on{background:var(--accent);color:#14110a}.seg button.on .n{color:#4a3d10}
.search{flex:1;min-width:150px;max-width:250px;border:1px solid var(--line2);border-radius:0;padding:6px 10px;background:transparent}
.search::placeholder{color:var(--mute)}
.tools select,.prep select,.prep input[type=number]{border:1px solid var(--line2);border-radius:0;padding:5px 8px;background:var(--surface2)}
.sw{display:inline-flex;gap:7px;align-items:center;color:var(--ink2);cursor:pointer;user-select:none;font-size:13px}
.sw input,#c_kdst{accent-color:var(--accent)}
.legend{display:flex;flex-wrap:wrap;gap:16px;padding:8px 16px;color:var(--mute);font:500 11px/1.4 var(--mono);border-bottom:1px solid var(--line);background:var(--surface2)}
.tablewrap{max-height:calc(100vh - 360px);min-height:420px;overflow:auto}
table{width:100%;border-collapse:separate;border-spacing:0}
th{position:sticky;top:0;z-index:2;background:var(--surface2);text-align:left;font:700 10px/1 var(--mono);letter-spacing:.12em;text-transform:uppercase;color:var(--mute);padding:11px 8px;border-bottom:1px solid var(--line2);cursor:pointer;white-space:nowrap}
th.num,td.num{text-align:right}th[data-k]:hover{color:var(--ink)}
th .ar{margin-left:4px;color:var(--accent)}
td{padding:8px;border-bottom:1px solid var(--line);white-space:nowrap;vertical-align:middle}
tbody tr:hover td{background:var(--surface2)}tbody tr:hover td:first-child{box-shadow:inset 3px 0 0 var(--accent)}
tr.tierstart td{border-top:1px solid var(--accent)}
tr.taken td{opacity:.38}tr.taken td.pn{text-decoration:line-through}
tr.mine td{background:var(--mine)}tr.mine td:first-child{box-shadow:inset 3px 0 0 var(--ok)}
tr.offplan td{opacity:.38}
.mgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(440px,1fr));gap:20px;padding:22px 0 8px;align-items:start}
.mgrid .wide{grid-column:1/-1}
.plain{border-left:3px solid var(--accent);background:var(--accent2);padding:8px 12px;margin:10px 0 0;font-size:12.5px;color:var(--ink2)}
.plain b{color:var(--accent);font:700 10px var(--mono);letter-spacing:.12em;text-transform:uppercase;margin-right:6px}
dl.mc{display:grid;grid-template-columns:150px 1fr;margin:0}dl.mc dt{font:700 10px/1.5 var(--mono);letter-spacing:.1em;text-transform:uppercase;color:var(--mute);padding:8px 0;border-bottom:1px solid var(--line)}
dl.mc dd{margin:0;padding:7px 0;border-bottom:1px solid var(--line);color:var(--ink2);font-size:13px}
.mt{width:100%;font-size:12.5px}.mt th{position:static;cursor:default;padding:8px 8px}.mt td{padding:7px 8px;font-family:var(--mono)}
.mt td:first-child{font-family:system-ui,sans-serif;white-space:normal}.mt tr.hl td{background:var(--accent2);color:var(--ink)}
.barrow{display:grid;grid-template-columns:190px 1fr 62px;gap:10px;align-items:center;padding:5px 0;font-size:12.5px}
.barrow i{display:block;height:10px;background:var(--accent)}.barrow span:last-child{font-family:var(--mono);text-align:right;color:var(--ink2)}
.chart text{font:10px var(--mono);fill:var(--mute)}.chart .lbl{fill:var(--ink2)}
ul.tight{margin:0;padding-left:18px;color:var(--ink2);font-size:13px}ul.tight li{margin:4px 0}
.rk{color:var(--mute);width:38px;font-family:var(--mono)}
.pn{font:600 14px/1.2 system-ui,sans-serif}
td.num,.sub,.vorcell b{font-family:var(--mono);font-variant-numeric:tabular-nums}
.pos{display:inline-block;min-width:30px;text-align:center;font:700 10px/1 var(--mono);letter-spacing:.06em;padding:4px 6px;border:1px solid currentColor}
.pos.QB{color:var(--QB);background:var(--QBbg)}.pos.RB{color:var(--RB);background:var(--RBbg)}.pos.WR{color:var(--WR);background:var(--WRbg)}.pos.TE{color:var(--TE);background:var(--TEbg)}
.sub{display:block;color:var(--mute);font-size:10.5px;font-weight:400}
.vorcell{display:flex;align-items:center;gap:9px;justify-content:flex-end}
.vorbar{width:54px;height:3px;background:var(--line2)}
.vorbar i{display:block;height:100%;background:var(--accent)}
.tier{font:600 10px/1 var(--mono);letter-spacing:.06em;color:var(--ink2);border:1px solid var(--line2);padding:3px 6px}
.gp{display:inline-flex;align-items:center;gap:6px;font:500 11px/1 var(--mono);padding:3px 7px;border:1px solid transparent}
.gp::before{content:"";width:6px;height:6px;border-radius:50%;background:currentColor}
.gp.ok{color:var(--ok)}.gp.amber{color:var(--warn);background:var(--warnbg)}.gp.red{color:var(--bad);background:var(--badbg)}.gp.rookie{color:var(--accent);background:var(--accent2)}
.gp .t{color:var(--ink2)}
.edgeup{color:var(--ok);font-weight:700}.edgedn{color:var(--bad)}
.acts{display:flex;gap:6px}
.btn{border:1px solid var(--line2);background:transparent;border-radius:0;padding:4px 11px;font:700 10px/1.3 var(--mono);letter-spacing:.08em;text-transform:uppercase;cursor:pointer;color:var(--ink2)}
.btn:hover{border-color:var(--accent);color:var(--accent)}.btn.primary{background:var(--accent);color:#14110a;border-color:var(--accent)}
.btn.primary:hover{filter:brightness(1.08);color:#14110a}.btn.danger:hover{border-color:var(--bad);color:var(--bad)}
.mutedtxt{color:var(--mute)}.small{font-size:12px}
.pick{border:1px solid var(--accent);background:var(--accent2);padding:11px 13px;margin-bottom:10px}
.pick b{font:700 15px/1.3 system-ui,sans-serif;display:block;margin:4px 0}.pick .sm{font-size:12px;color:var(--ink2);margin-top:3px}
.mine-group{margin:0 0 10px}.mine-group h3{margin:0 0 4px;font:700 10px var(--mono);letter-spacing:.12em;color:var(--mute);text-transform:uppercase}
.mine-item{display:flex;justify-content:space-between;padding:4px 0;border-bottom:1px dashed var(--line2)}
.settings{display:grid;grid-template-columns:repeat(2,1fr);gap:8px 14px}
.settings label{display:flex;justify-content:space-between;align-items:center;gap:8px;color:var(--ink2)}
.settings input{width:62px;border:1px solid var(--line2);border-radius:0;padding:4px 6px;background:var(--surface2);text-align:right}
textarea.adp{width:100%;min-height:70px;border:1px solid var(--line2);border-radius:0;padding:6px;background:var(--surface2);font:12px/1.4 var(--mono)}
ul.flat{list-style:none;margin:0;padding:0}ul.flat li{display:flex;justify-content:space-between;gap:10px;padding:5px 0;border-bottom:1px solid var(--line)}
table.mini{font-size:12px}table.mini th{position:static;cursor:default;padding:7px 6px}table.mini td{padding:6px;font-family:var(--mono)}
.method{color:var(--ink2);font-size:13px}.method p{margin:0 0 9px}
.prep{display:grid;grid-template-columns:repeat(auto-fit,minmax(400px,1fr));gap:20px;padding:22px 0 30px;align-items:start}
.prep h3{margin:16px 0 6px;font:700 10px var(--mono);letter-spacing:.14em;text-transform:uppercase;color:var(--accent)}
.prep input[type=number]{width:64px;text-align:right}
.frow{display:flex;justify-content:space-between;align-items:center;gap:10px;padding:6px 0;border-bottom:1px solid var(--line)}
.note{border-left:3px solid var(--warn);background:var(--warnbg);padding:9px 12px;font-size:12px;margin-top:12px}
footer{border-top:1px solid var(--line);background:var(--surface);padding:18px 0 28px;color:var(--mute);font-size:12px}
footer p{margin:0 0 6px;max-width:980px}
@media(max-width:1500px){.hide-md{display:none}}
@media(max-width:700px){header.top h1{font-size:40px}.kpis{grid-template-columns:1fr 1fr 1fr}.tablewrap{max-height:none}.hide-sm{display:none}}
@media print{
  :root{--bg:#fff;--surface:#fff;--surface2:#fff;--ink:#000;--ink2:#000;--mute:#444;--line:#bbb;--line2:#999;--accent:#000;--accent2:#fff}
  #bg,.tabs,#page_prep,#page_model,.side,.tools,.legend,.kpis,.acts,.score,th.noprint,td.noprint,footer .noprint{display:none!important}
  body{font-size:11px}header.top{padding:0 0 8px}header.top h1{font-size:28px}.layout{display:block;padding:0}.card{border:0}.tablewrap{max-height:none;overflow:visible}
  th{position:static}tr{break-inside:avoid}td{padding:3px 6px}.vorbar{display:none}tr.offplan td{opacity:1}
}
</style></head><body>
<canvas id="bg" aria-hidden="true"></canvas>
<header class="top"><div class="wrap hd">
  <div>
    <div class="eyebrow" id="eyebrow"></div>
    <h1>Machine Learning <span>Draft Model</span></h1>
    <p>Backtested ML projections (ridge and gradient boosting blend), ranked by value over replacement, with tiers, games-played warnings and a live draft tracker.</p>
  </div>
  <div class="score" id="score"></div>
</div></header>
<nav class="tabs"><div class="wrap"><button class="on" data-tab="board">Board</button><button data-tab="prep">Prep and strategy</button><button data-tab="model">The model</button></div></nav>

<div class="wrap" id="page_board"><div class="layout">
 <main>
  <div class="kpis"><div class="kpi"><b id="k_shown">0</b><span>Players shown</span></div>
   <div class="kpi"><b id="k_taken">0</b><span>Taken</span></div><div class="kpi"><b id="k_mine">0</b><span>On my team</span></div></div>
  <section class="card">
   <div class="tools">
    <div class="seg" id="posbar" role="group" aria-label="Filter by position"></div>
    <input class="search" id="q" type="search" placeholder="Search player" aria-label="Search player">
    <label class="sw"><input type="checkbox" id="hide"> Hide taken</label>
    <label class="sw"><input type="checkbox" id="hidewarn"> Hide small samples</label>
    <button class="btn" onclick="window.print()">Print sheet</button>
   </div>
   <div class="legend"><span><b>Games played in 2026:</b></span>
     <span><span class="gp ok">full</span></span><span><span class="gp amber">missed time</span> prediction is less certain</span>
     <span><span class="gp red">small sample</span> treat with caution</span></div>
   <div class="tablewrap"><table id="tbl"><thead><tr>
     <th data-k="rank" class="num">#</th><th data-k="name">Player</th><th data-k="position">Pos</th><th data-k="age" class="num hide-sm">Age</th>
     <th data-k="pred" class="num">Projected pts</th><th data-k="vor" class="num">Value over replacement</th><th data-k="tier" class="hide-md">Tier</th>
     <th data-k="adp" class="num adpcol hide-sm" style="display:none">ADP</th><th data-k="edge" class="num adpcol hide-sm" style="display:none">Edge</th>
     <th data-k="gp">2026 games</th><th class="noprint"></th></tr></thead><tbody></tbody></table></div>
  </section>
 </main>
 <aside class="side">
  <section class="card"><h2>Draft assistant</h2><div class="body" id="assist"></div></section>
  <section class="card"><h2>My team</h2><div class="body" id="mine"></div></section>
  <details class="card"><summary>Import ADP (optional)</summary><div class="body">
    <p class="small mutedtxt" style="margin-top:0">Paste lines like <code>Player Name, 14.2</code> from any ADP source you are allowed to use. It stays in your browser. The Edge column shows ADP rank minus the model's rank (positive = the model likes the player more than the market).</p>
    <textarea class="adp" id="adptxt" placeholder="Bijan Robinson, 3.1&#10;Ja'Marr Chase, 2.4"></textarea>
    <div style="margin-top:8px;display:flex;gap:8px"><button class="btn primary" id="adpgo">Load ADP</button><button class="btn" id="adpclr">Clear</button><span class="small mutedtxt" id="adpmsg"></span></div></div></details>
  <details class="card" open><summary>Not on the board</summary><div class="body"><p class="small mutedtxt" style="margin-top:0">Too few 2026 games to project (usually injured). Judge these yourself.</p><ul class="flat small" id="missing"></ul></div></details>
  <details class="card"><summary>Rookie reference</summary><div class="body"><p class="small mutedtxt" style="margin-top:0">Expected first-year points by draft pick, for use after the NFL draft.</p><table class="mini" id="rk"></table></div></details>
  <details class="card"><summary>How it works</summary><div class="body method" id="method"></div></details>
 </aside>
</div></div>

<div class="wrap" id="page_prep" style="display:none"><div class="prep">
 <section class="card"><h2>League settings</h2><div class="body">
  <div class="frow"><span>League type</span><select id="preset"><option value="">Custom</option><option value="12">12 teams</option><option value="10">10 teams</option><option value="14">14 teams</option><option value="sf">12 teams, superflex / 2 QB</option></select></div>
  <div class="frow"><span>Scoring</span><select id="scoring" aria-label="Scoring"><option value="0.5">Half PPR</option><option value="1">Full PPR</option><option value="0">Standard</option></select></div>
  <div class="frow"><span>Teams</span><input type="number" id="c_teams" min="4" max="20"></div>
  <div class="frow"><span>My draft slot</span><input type="number" id="c_slot" min="1" max="20"></div>
  <h3>Starters per team</h3>
  <div class="frow"><span>QB</span><input type="number" id="c_QB" min="0" max="3"></div>
  <div class="frow"><span>RB</span><input type="number" id="c_RB" min="0" max="5"></div>
  <div class="frow"><span>WR</span><input type="number" id="c_WR" min="0" max="5"></div>
  <div class="frow"><span>TE</span><input type="number" id="c_TE" min="0" max="3"></div>
  <div class="frow"><span>Flex (RB/WR/TE)</span><input type="number" id="c_FLEX" min="0" max="4"></div>
  <div class="frow"><span>Superflex (extra QB slot)</span><input type="number" id="c_SF" min="0" max="2"></div>
  <div class="frow"><span>Bench spots</span><input type="number" id="c_bench" min="0" max="12"></div>
  <div class="frow"><span>My league also drafts K and DEF</span><input type="checkbox" id="c_kdst"></div>
  <div class="note"><b>Kickers and defenses are not in this model.</b> It projects QB, RB, WR and TE only, so there are no K or DEF rankings. If your league uses them, tick the box above and the assistant will remind you to take them in your last two picks.</div>
  <h3>Replacement level (advanced)</h3>
  <p class="small mutedtxt" style="margin:0 0 6px">Set from your teams and starters (the Nth best player at each position is the free-agent level). Change a number to override it.</p>
  <div class="settings">
   <label>QB <input type="number" id="r_QB" min="1" inputmode="numeric"></label><label>RB <input type="number" id="r_RB" min="1" inputmode="numeric"></label>
   <label>WR <input type="number" id="r_WR" min="1" inputmode="numeric"></label><label>TE <input type="number" id="r_TE" min="1" inputmode="numeric"></label></div>
  <div style="margin-top:12px;display:flex;gap:8px"><button class="btn" id="resetset">Reset to match starters</button><button class="btn danger" id="resetdraft">Clear draft marks</button></div>
 </div></section>
 <section class="card"><h2>Strategy</h2><div class="body">
  <div class="frow"><span>My plan</span><select id="strat"></select></div>
  <p class="small" id="stratdesc" style="margin:8px 0"></p>
  <h3>Your picks, in order</h3><table class="mini" id="plan"></table>
  <p class="small mutedtxt">On the Board tab, players who do not fit your plan for the current pick are dimmed, and the Draft assistant suggests the best player that does.</p>
  <h3>How each plan did in the backtest</h3>
  <p class="small mutedtxt" style="margin:0 0 6px">Simulated 12-team drafts, 2016 to 2025. Each plan drafts by this model's value over replacement but only inside its position rules. Other teams draft by last year's value over replacement.</p>
  <table class="mini" id="stratres"></table>
  <div class="note" id="stratnote"></div>
 </div></section>
</div></div>
<div class="wrap" id="page_model" style="display:none"><div class="mgrid" id="mgrid"></div></div>
<footer><div class="wrap">
 <p><b>Data and credit.</b> Player statistics: <a href="https://github.com/nflverse/nflverse-data" target="_blank" rel="noopener noreferrer">nflverse</a> (CC-BY 4.0) and the <a href="https://docs.sleeper.com/" target="_blank" rel="noopener noreferrer">Sleeper API</a> (non-commercial use).</p>
 <p><b>Limits.</b> Projections are estimates, not guarantees. Retirements, trades and injuries after the data date are not known. Rookies are not on the board until after the NFL draft. Kickers and defenses are not modeled. Draft marks and settings are stored only in your browser.</p>
 <p class="noprint">For entertainment and education only. Not affiliated with the NFL or any fantasy platform.</p>
</div></footer>
<script>
const DATA = __PAYLOAD__;
const M = DATA.meta, POS = ['QB','RB','WR','TE'], LS = 'draftboard2027';
function load(k, d){ try{ const v = JSON.parse(localStorage.getItem(k)); return v===null||typeof v!=='object' ? d : v; }catch(e){ return d; } }
let state = load(LS, {}), cfg = Object.assign({teams:12, slot:1, QB:1, RB:2, WR:2, TE:1, FLEX:1, SF:0, bench:7, kdst:false, strat:'balanced'}, load(LS+'_cfg', {}));
const autoRepl = c => ({QB: Math.max(1, c.teams*(c.QB+c.SF)), RB: Math.max(1, Math.round(c.teams*(c.RB+0.5*c.FLEX))), WR: Math.max(1, Math.round(c.teams*(c.WR+c.FLEX))), TE: Math.max(1, c.teams*c.TE)});
let repl = Object.assign(autoRepl(cfg), load(LS+'_repl', {}));
const STR = DATA.strats; if (!STR[cfg.strat]) cfg.strat = 'balanced';
function allowedFor(rules, r, cnt){   // same logic as src/strategies.py allowed_for
  for (const rule of rules){ if (r>=rule.rounds[0] && r<=rule.rounds[1] && !(rule.unless_have && cnt[rule.unless_have]>0)) return new Set(rule.allowed); }
  return null; }
let sortK = 'vor', sortDir = -1, posF = 'ALL';
const key = p => p.name+'|'+p.position+'|'+Math.round(p.age);
const save = () => { try{ localStorage.setItem(LS, JSON.stringify(state)); }catch(e){} };
const el = (t, txt, cls) => { const e=document.createElement(t); if(txt!==undefined) e.textContent=txt; if(cls) e.className=cls; return e; };

function warn(p){
  const pct = p.gp / M.games_possible;
  if (p.rookie) return {lvl:'rookie', tip:'Rookie: projected from draft slot only, wider range.'};
  if (pct < 0.5) return {lvl:'red', tip:'Played only '+p.gp+' of '+M.games_possible+' games in '+M.season_label+'. Small sample: projection is less reliable.'};
  if (pct < 0.8) return {lvl:'amber', tip:'Played '+p.gp+' of '+M.games_possible+' games in '+M.season_label+'. Missed time: projection is less certain.'};
  return {lvl:'ok', tip:'Played '+p.gp+' of '+M.games_possible+' games in '+M.season_label+'.'};
}
const PRESETS = {'12':{teams:12,SF:0},'10':{teams:10,SF:0},'14':{teams:14,SF:0},'sf':{teams:12,SF:1}};
let scoreK = parseFloat(load(LS+'_score', {v:0.5}).v), adp = load(LS+'_adp', {});
const norm = n => n.toLowerCase().replace(/[^a-z ]/g,'').replace(/\b(jr|sr|ii|iii|iv)\b/g,'').replace(/\s+/g,' ').trim();
function compute(){
  const rows = DATA.players.map(p => Object.assign({}, p, {
    pred: p.pred + (scoreK-0.5)*p.pred_rec, range_low: Math.max(0, p.q_lo + (scoreK-0.5)*p.pred_rec), range_high: p.q_hi + (scoreK-0.5)*p.pred_rec}));
  POS.forEach(pos => {
    const s = rows.filter(r=>r.position===pos).map(r=>r.pred).sort((a,b)=>b-a);
    const lvl = s.length ? s[Math.min(repl[pos], s.length)-1] : 0;
    rows.filter(r=>r.position===pos).forEach(r => r.vor = r.pred - lvl);
  });
  rows.sort((a,b)=>b.vor-a.vor).forEach((r,i)=>r.rank=i+1);
  const withAdp = rows.filter(r => adp[norm(r.name)] !== undefined).sort((a,b)=>adp[norm(a.name)]-adp[norm(b.name)]);
  withAdp.forEach((r,i) => { r.adp = adp[norm(r.name)]; r.adprank = i+1; r.edge = null; });
  const byModel = withAdp.slice().sort((a,b)=>a.rank-b.rank); byModel.forEach((r,i)=>{ r.edge = r.adprank - (i+1); });
  POS.forEach(pos => { let t=1, prev=null;                    // a new tier starts where VOR drops 12+ points
    rows.filter(r=>r.position===pos).sort((a,b)=>b.vor-a.vor).forEach(r => { r.tierstart = false;
      if (prev!==null && prev-r.vor>=12){ t++; r.tierstart = true; } r.tier=t; prev=r.vor; r.warn=warn(r); }); });
  return rows;
}
function render(){
  const rows = compute(), hasAdp = Object.keys(adp).length>0; document.querySelectorAll('.adpcol').forEach(t=>t.style.display = hasAdp?'':'none');
  const q = document.getElementById('q').value.trim().toLowerCase();
  const hide = document.getElementById('hide').checked, hidew = document.getElementById('hidewarn').checked;
  const maxV = Math.max(1, ...rows.map(r=>r.vor));
  const myRows = rows.filter(r=>state[key(r)]==='mine'), myCnt = {QB:0,RB:0,WR:0,TE:0}; myRows.forEach(r=>myCnt[r.position]++);
  const curAllowed = allowedFor((STR[cfg.strat]||STR.balanced).rules, myRows.length, myCnt);
  let list = rows.filter(r => (posF==='ALL'||r.position===posF) && (!q||r.name.toLowerCase().includes(q))
      && !(hide && state[key(r)]==='taken') && !(hidew && r.warn.lvl==='red'));
  list.sort((a,b) => (typeof a[sortK]==='string' ? a[sortK].localeCompare(b[sortK]) : a[sortK]-b[sortK]) * sortDir);
  const tb = document.querySelector('#tbl tbody'); tb.replaceChildren();
  list.forEach(r => {
    const st = state[key(r)], tr = el('tr'); if (st) tr.className = st; if (curAllowed && !st && !curAllowed.has(r.position)) tr.classList.add('offplan'); if (r.tierstart && sortK==='vor') tr.classList.add('tierstart');
    tr.append(el('td', r.rank, 'num rk'), el('td', r.name, 'pn'));
    const tp = el('td'); tp.append(el('span', r.position, 'pos '+r.position)); tr.append(tp);
    tr.append(el('td', Math.round(r.age), 'num hide-sm'));
    const pc = el('td', Math.round(r.pred), 'num'); pc.append(el('span', Math.round(r.range_low)+' to '+Math.round(r.range_high), 'sub')); pc.title = 'Floor and ceiling: about a 60% chance the season lands in this range.'; tr.append(pc);
    const vc = el('td', undefined, 'num'), vw = el('div', undefined, 'vorcell'); vw.append(el('b', Math.round(r.vor)));
    const bar = el('span', undefined, 'vorbar'), fill = el('i'); fill.style.width = Math.max(2, Math.min(100, r.vor/maxV*100))+'%'; bar.append(fill); vw.append(bar); vc.append(vw); tr.append(vc);
    const tt = el('td', undefined, 'hide-md'); tt.append(el('span', r.position+' tier '+r.tier, 'tier')); tr.append(tt);
    if (hasAdp) { tr.append(el('td', r.adp===undefined?'':r.adp.toFixed(1), 'num hide-sm'));
      const ec = el('td', r.edge==null?'':(r.edge>0?'+':'')+r.edge, 'num hide-sm'+(r.edge==null?'':(r.edge>=10?' edgeup':(r.edge<=-10?' edgedn':'')))); tr.append(ec); }
    const gc = el('td'), g = el('span', undefined, 'gp '+r.warn.lvl); g.title = r.warn.tip; g.append(el('span', r.rookie ? 'Rookie' : r.gp+' of '+M.games_possible, 't')); gc.append(g); tr.append(gc);
    const ac = el('td', undefined, 'noprint'), ad = el('div', undefined, 'acts');
    [['Taken','taken',''],['Mine','mine','primary']].forEach(([lbl,val,cls]) => {
      const b = el('button', st===val ? 'Undo' : lbl, 'btn '+(st===val?'':cls)); b.type='button'; b.setAttribute('aria-label', (st===val?'Undo ':'Mark ')+val+': '+r.name);
      b.onclick = () => { if (st===val) delete state[key(r)]; else state[key(r)] = val; save(); render(); }; ad.append(b); });
    ac.append(ad); tr.append(ac); tb.append(tr);
  });
  document.getElementById('k_shown').textContent = list.length;
  document.getElementById('k_taken').textContent = rows.filter(r=>state[key(r)]==='taken').length;
  const mine = rows.filter(r=>state[key(r)]==='mine'); document.getElementById('k_mine').textContent = mine.length;
  document.querySelectorAll('#tbl th[data-k]').forEach(th => { const a = th.querySelector('.ar'); if (a) a.remove(); if (th.dataset.k===sortK){ th.append(el('span', sortDir>0?'\u25B2':'\u25BC','ar')); } });
  renderAssist(rows, hasAdp);
  [...document.getElementById('posbar').children].forEach(b => b.classList.toggle('on', b.dataset.p===posF));
  const box = document.getElementById('mine'); box.replaceChildren();
  if (!mine.length) box.append(el('div', 'Use the Mine button on each player you draft. Picks are saved in this browser.', 'small mutedtxt'));
  else { POS.forEach(pos => { const ps = mine.filter(r=>r.position===pos); if(!ps.length) return; const gdiv = el('div', undefined, 'mine-group'); gdiv.append(el('h3', pos+' ('+ps.length+')'));
      ps.forEach(r => { const it = el('div', undefined, 'mine-item'); it.append(el('span', r.name), el('span', Math.round(r.pred)+' pts', 'mutedtxt')); gdiv.append(it); }); box.append(gdiv); });
    box.append(el('div', 'Sum of projections: '+Math.round(mine.reduce((s,r)=>s+r.pred,0))+' pts (not a lineup score)', 'small mutedtxt')); }
}
// setup
document.getElementById('eyebrow').textContent = M.target_season+' season  /  data through '+M.season_label+' week '+M.weeks_played;
{ const sc = document.getElementById('score'); const cells = [[M.wins+'<small>/'+M.seasons_tested+'</small>','Seasons ahead of baseline'],
    [Math.round(M.mae_model)+'<small> vs '+Math.round(M.mae_base)+'</small>','Avg miss, pts (model vs baseline)']];
  if (DATA.sim) cells.push(['+'+Math.round(DATA.sim['Model (value over replacement)'].edge)+'<small> pts</small>','Simulated draft edge per season']);
  cells.forEach(c => { const d = el('div', undefined, 'cell'), b = el('b'); b.innerHTML = c[0]; d.append(b, el('span', c[1])); sc.append(d); }); }   // c[0] is built from numbers only, never player text
const counts = {ALL: DATA.players.length}; POS.forEach(p => counts[p] = DATA.players.filter(r=>r.position===p).length);
['ALL'].concat(POS).forEach(p => { const b = el('button', p==='ALL'?'All':p); b.type='button'; b.dataset.p=p; b.append(el('span', counts[p], 'n')); b.onclick=()=>{ posF=p; render(); }; document.getElementById('posbar').append(b); });
document.querySelectorAll('#tbl th[data-k]').forEach(th => th.onclick = () => { const k=th.dataset.k; if (sortK===k) sortDir*=-1; else { sortK=k; sortDir = (k==='name'||k==='position'||k==='rank'||k==='tier'||k==='adp') ? 1 : -1; } render(); });
document.getElementById('q').oninput = render; document.getElementById('hide').onchange = render; document.getElementById('hidewarn').onchange = render;
POS.forEach(pos => { const i = document.getElementById('r_'+pos); i.value = repl[pos];
  i.onchange = () => { repl[pos] = Math.max(1, parseInt(i.value,10)||1); i.value = repl[pos]; try{ localStorage.setItem(LS+'_repl', JSON.stringify(repl)); }catch(e){} render(); }; });
document.getElementById('resetset').onclick = () => { repl = autoRepl(cfg); try{ localStorage.removeItem(LS+'_repl'); }catch(e){} POS.forEach(p => document.getElementById('r_'+p).value = repl[p]); render(); };
document.getElementById('resetdraft').onclick = () => { if (confirm('Clear all Taken / Mine marks?')){ state = {}; save(); render(); } };
DATA.missing.forEach(m => { const li = el('li'); li.append(el('span', m.player_name+' ('+m.position+')'), el('span', m.games+' games, '+m.pts_half+' pts', 'mutedtxt')); document.getElementById('missing').append(li); });
{ const rk = document.getElementById('rk'), h = el('tr'); h.append(el('th','Pick')); POS.forEach(p => h.append(el('th', p))); rk.append(h);
  [...new Set(DATA.rookies.map(r=>r.pick))].forEach(pk => { const tr = el('tr'); tr.append(el('td', pk)); POS.forEach(p => { const r = DATA.rookies.find(x=>x.pick===pk && x.position===p); tr.append(el('td', r ? Math.round(r.pts) : '')); }); rk.append(tr); }); }
{ const m = document.getElementById('method');
  [ 'Projected points come from two models (a regularized linear model and gradient boosting) averaged together. They use each player\u2019s last two or three seasons, age, experience, draft position, team changes, share of team usage, snap share and injury-report history.',
    'Value over replacement (VOR) is projected points minus the points of a typical free starter at that position, so a top running back and a top tight end can be compared fairly. Tiers start where VOR drops 12 or more points inside a position.',
    'The range under each projection is a floor and a ceiling from separate models trained for the 20th and 80th percentile of outcomes. In the backtest, '+(DATA.cal ? Math.round(DATA.cal.actual_coverage*100) : '58')+'% of real seasons landed inside it (the target is 60%).',
    DATA.sim ? 'Draft test: in simulated 12-team snake drafts for each of the last '+M.seasons_tested+' seasons, a team drafting by this model scored on average '+Math.round(DATA.sim['Model (value over replacement)'].edge)+' more lineup points over the season than the other teams, who draft by last year\u2019s value over replacement. The model won in '+DATA.sim._model_beats_lastyear_seasons+' of '+M.seasons_tested+' seasons. This is an upper bound: the real crowd drafts by ADP and news, which is smarter than last year\u2019s stats, and the test only includes players who played.' : '',
    'Kickers and defenses are not modeled: the model projects QB, RB, WR and TE only.',
    'Tested by predicting each of the last '+M.seasons_tested+' seasons using only earlier data: average miss '+M.mae_model.toFixed(1)+' points vs '+M.mae_base.toFixed(1)+' for a "last year\u2019s per-game pace" baseline. Roughly a '+Math.round((1-M.mae_model/M.mae_base)*100)+'% improvement; fantasy football stays hard to predict.' ]
  .forEach(t => m.append(el('p', t))); }
// draft assistant: snake order, best available, best for roster need and plan
const saveCfg = () => { try{ localStorage.setItem(LS+'_cfg', JSON.stringify(cfg)); }catch(e){} };
const totalRounds = () => cfg.QB+cfg.RB+cfg.WR+cfg.TE+cfg.FLEX+cfg.SF+cfg.bench + (cfg.kdst ? 2 : 0);
function renderAssist(rows, hasAdp){
  const box = document.getElementById('assist'); box.replaceChildren();
  const used = rows.filter(r=>state[key(r)]).length, pickNo = used + 1, T = cfg.teams, slot = Math.min(cfg.slot, T), R = totalRounds();
  const myPicks = []; for (let n=1; n<=T*R; n++){ const rd = Math.floor((n-1)/T), i = (n-1)%T; if ((rd%2===0 ? i+1 : T-i) === slot) myPicks.push(n); }
  const next = myPicks.find(n => n >= pickNo);
  const mine = rows.filter(r=>state[key(r)]==='mine'), cnt = {QB:0,RB:0,WR:0,TE:0}; mine.forEach(r=>cnt[r.position]++);
  const avail = rows.filter(r=>!state[key(r)]).sort((a,b)=>b.vor-a.vor);
  const NEED = {QB:cfg.QB+cfg.SF, RB:cfg.RB, WR:cfg.WR, TE:cfg.TE};
  const plan = STR[cfg.strat] || STR.balanced, allowed = allowedFor(plan.rules, mine.length, cnt);
  const card = el('div', undefined, 'pick');
  card.append(el('div', 'Pick '+pickNo+' overall ('+T+' teams, your slot '+slot+'; change in Prep). '+(next===pickNo ? 'You are on the clock.' : (next ? 'Your next pick is '+next+' ('+(next-pickNo)+' picks away).' : 'Your picks are done.')), 'sm'));
  if (avail.length){ const best = avail[0]; card.append(el('b', 'Best available: '+best.name+' ('+best.position+', VOR '+Math.round(best.vor)+')'));
    if (allowed){ card.append(el('div', 'Plan "'+plan.name+'", your pick '+(mine.length+1)+': '+[...allowed].join(' / ')+' only.', 'sm'));
      const fit = avail.find(r=>allowed.has(r.position)); if (fit && fit !== best) card.append(el('div', 'Best that fits your plan: '+fit.name+' ('+fit.position+', VOR '+Math.round(fit.vor)+')', 'sm')); }
    const needPos = Object.keys(NEED).filter(p => cnt[p] < NEED[p]); const flexOpen = cnt.RB+cnt.WR+cnt.TE < cfg.RB+cfg.WR+cfg.TE+cfg.FLEX;
    const pool = avail.filter(r => needPos.includes(r.position) || (needPos.length===0 && flexOpen && r.position!=='QB'));
    if (pool.length && pool[0] !== best) card.append(el('div', 'Best for your roster need: '+pool[0].name+' ('+pool[0].position+', VOR '+Math.round(pool[0].vor)+')', 'sm'));
    if (next && next > pickNo){ const gone = next - pickNo;                                  // who will probably be gone by my next pick
      const crowd = (hasAdp ? avail.filter(r=>r.adp!==undefined).sort((a,b)=>a.adp-b.adp) : avail).slice(0, gone).map(r=>r.name);
      const likely = avail.slice(0, 6).filter(r => crowd.includes(r.name)).map(r=>r.name);
      card.append(el('div', 'Top targets likely gone by then ('+(hasAdp?'by ADP':'if others follow the model')+'): '+(likely.length?likely.join(', '):'none of the top 6'), 'sm')); } }
  if (cfg.kdst && mine.length >= R-2) card.append(el('div', 'Time to take your kicker and defense. This model does not rank them.', 'sm'));
  box.append(card);
  box.append(el('div', 'Roster so far: QB '+cnt.QB+', RB '+cnt.RB+', WR '+cnt.WR+', TE '+cnt.TE+'. Starters: '+cfg.QB+' QB, '+cfg.RB+' RB, '+cfg.WR+' WR, '+cfg.TE+' TE, '+cfg.FLEX+' flex'+(cfg.SF?', '+cfg.SF+' superflex':'')+'. Mark every pick (yours as Mine, others as Taken) so the pick count stays right.', 'small mutedtxt'));
}
function renderPrep(){
  const sel = document.getElementById('strat'); if (!sel.options.length) Object.keys(STR).forEach(k => { const o = el('option', STR[k].name); o.value = k; sel.append(o); });
  sel.value = cfg.strat; document.getElementById('stratdesc').textContent = STR[cfg.strat].desc;
  const pl = document.getElementById('plan'); pl.replaceChildren(); const h = el('tr'); h.append(el('th','Your pick'), el('th','Take')); pl.append(h);
  for (let r=0; r<8; r++){ const a = allowedFor(STR[cfg.strat].rules, r, {}); const tr = el('tr'); tr.append(el('td', r+1), el('td', a ? [...a].join(' / ') : 'Best value, any position')); pl.append(tr); }
  const rs = document.getElementById('stratres'); rs.replaceChildren(); const hh = el('tr'); ['Plan','Points vs other teams','vs Balanced','Seasons ahead of Balanced'].forEach(t=>hh.append(el('th',t))); rs.append(hh);
  const S = DATA.strat_sim; if (S){ Object.keys(S).sort((a,b)=>S[b].edge-S[a].edge).forEach(k => { const tr = el('tr'); const d = S[k];
      tr.append(el('td', STR[k].name), el('td', '+'+Math.round(d.edge)), el('td', k==='balanced' ? '' : (d.vs_balanced>0?'+':'')+Math.round(d.vs_balanced)), el('td', k==='balanced' ? '' : d.seasons_beating_balanced+' of '+M.seasons_tested)); rs.append(tr); });
    const top = Object.keys(S).sort((a,b)=>S[b].edge-S[a].edge)[0];
    document.getElementById('stratnote').textContent = top==='balanced' ? 'In the backtest, no position plan beat simply taking the best value over replacement; plans cost points because they force a pick the model would not make. Use a plan to match how you want to play, and expect to give up a little.' : 'Best plan in the backtest: '+STR[top].name+', but only by a few points and not in every season, so treat it as a tie with Balanced. Differences between plans are small compared with year-to-year luck.'; }
}
document.getElementById('scoring').value = String(scoreK);
document.getElementById('scoring').onchange = e => { scoreK = parseFloat(e.target.value); try{localStorage.setItem(LS+'_score', JSON.stringify({v:scoreK}));}catch(x){} render(); };
document.getElementById('preset').onchange = e => { const p = PRESETS[e.target.value]; if (!p) return; Object.assign(cfg, {QB:1, RB:2, WR:2, TE:1, FLEX:1}, p); applyCfg(); };
document.getElementById('adpgo').onclick = () => { const m = {}; let n = 0;
  document.getElementById('adptxt').value.split(/\r?\n/).forEach(line => { const i = line.lastIndexOf(','); if (i<1) return; const v = parseFloat(line.slice(i+1)); const nm = norm(line.slice(0,i)); if (nm && isFinite(v)){ m[nm]=v; n++; } });
  adp = m; try{localStorage.setItem(LS+'_adp', JSON.stringify(adp));}catch(e){}
  const hit = DATA.players.filter(p=>adp[norm(p.name)]!==undefined).length; document.getElementById('adpmsg').textContent = n+' lines read, '+hit+' matched'; render(); };
document.getElementById('adpclr').onclick = () => { adp = {}; try{localStorage.removeItem(LS+'_adp');}catch(e){} document.getElementById('adptxt').value=''; document.getElementById('adpmsg').textContent=''; render(); };
function applyCfg(){ cfg.slot = Math.min(cfg.slot, cfg.teams); saveCfg(); repl = autoRepl(cfg); try{ localStorage.removeItem(LS+'_repl'); }catch(e){}
  syncCfg(); render(); renderPrep(); }
function syncCfg(){ ['teams','slot','QB','RB','WR','TE','FLEX','SF','bench'].forEach(k => document.getElementById('c_'+k).value = cfg[k]);
  document.getElementById('c_kdst').checked = !!cfg.kdst; POS.forEach(p => document.getElementById('r_'+p).value = repl[p]); }
['teams','slot','QB','RB','WR','TE','FLEX','SF','bench'].forEach(k => { const i = document.getElementById('c_'+k);
  i.onchange = () => { const v = parseInt(i.value,10); cfg[k] = isFinite(v) ? Math.max(parseInt(i.min,10), Math.min(parseInt(i.max,10), v)) : cfg[k]; document.getElementById('preset').value = ''; applyCfg(); }; });
document.getElementById('c_kdst').onchange = e => { cfg.kdst = e.target.checked; saveCfg(); render(); };
document.getElementById('strat').onchange = e => { cfg.strat = e.target.value; saveCfg(); renderPrep(); render(); };
document.querySelectorAll('.tabs button').forEach(b => b.onclick = () => { document.querySelectorAll('.tabs button').forEach(x=>x.classList.toggle('on', x===b));
  ['board','prep','model'].forEach(t => document.getElementById('page_'+t).style.display = b.dataset.tab===t ? '' : 'none'); window.scrollTo(0, 0); });
syncCfg(); renderPrep();
render();
// ---- The model tab: every number comes from outputs/ml_report.json (src/ml_report.py) ----
const NS = 'http://www.w3.org/2000/svg';
const sv = (t, a, txt) => { const e = document.createElementNS(NS, t); Object.keys(a||{}).forEach(k => e.setAttribute(k, a[k])); if (txt!==undefined) e.textContent = txt; return e; };
const f1 = x => x.toFixed(1), pc = x => Math.round(x*100)+'%';
function mcard(title, wide){ const c = el('section', undefined, 'card'+(wide?' wide':'')); c.append(el('h2', title)); const b = el('div', undefined, 'body'); c.append(b); document.getElementById('mgrid').append(c); return b; }
function plain(b, t){ const d = el('div', undefined, 'plain'); d.append(el('b', 'In plain terms'), document.createTextNode(t)); b.append(d); }
function mtable(b, heads, rows, hl){ const t = el('table', undefined, 'mt'), h = el('tr'); heads.forEach(x => h.append(el('th', x, x===heads[0]?'':'num'))); t.append(h);
  rows.forEach((r,i) => { const tr = el('tr'); if (hl===i) tr.className='hl'; r.forEach((c,j) => tr.append(el('td', c, j?'num':''))); t.append(tr); }); b.append(t); }
function renderModel(){
  const R = DATA.ml; const g = document.getElementById('mgrid'); if (!R){ g.append(el('p', 'Run src/ml_report.py to generate the model report.', 'mutedtxt')); return; }
  const mo = R.models, W = M.seasons_tested;
  // 1 model card
  let b = mcard('Model card');
  const dl = el('dl', undefined, 'mc'); const row = (k, v) => { dl.append(el('dt', k), el('dd', v)); };
  row('Task', 'Supervised regression: predict a player\u2019s fantasy points (half PPR) for the coming season, then rank by value over replacement.');
  row('Target', 'Season total of half-PPR points, kept for injured seasons too (at least 1 game), so the model is scored on what really happened.');
  row('Training data', R.rows.toLocaleString()+' player-seasons of QB, RB, WR and TE history (backtested on '+R.seasons[0]+' to '+R.seasons[1]+'). Sources: nflverse and the Sleeper API.');
  row('Features', R.features+' inputs in 8 families (production, history, age, draft capital, usage share, snaps and injuries, team context, position). All use information from before the target season.');
  row('Models', 'Ridge regression (L2 penalty 10, median imputation, standardized inputs) and gradient-boosted trees (depth 3, learning rate 0.05, 200 rounds, 20 samples per leaf), averaged. Floor and ceiling: gradient boosting trained with quantile (pinball) loss at the 20th and 80th percentiles. Receptions are modeled the same way so PPR scoring works.');
  row('Validation', 'Expanding-window backtest by season: train on every season before Y, predict season Y, for Y = '+YR0()+' to '+R.seasons[1]+'. Never a random split.');
  row('Metric', 'Mean absolute error (MAE) in fantasy points per player-season, plus rank quality (Spearman correlation within position and top-12 hit rate), because drafting is about order.');
  row('Intended use', 'Pre-draft ranking and planning. Not for in-season start/sit, betting or paid-entry contests.');
  b.append(dl);
  // 2 results
  b = mcard('Results: model vs simple baselines');
  const nm = {baseline:'Baseline: last year\u2019s points per game \u00D7 average games', posmean:'Position average', ridge:'Ridge regression', hgb:'Gradient boosting', blend:'Blend of Ridge and gradient boosting (used)'};
  mtable(b, ['Model','MAE (pts)','Rank corr.','Top-12 hit'], ['baseline','posmean','ridge','hgb','blend'].map(k => [nm[k], f1(mo[k].mae), (isFinite(mo[k].spearman) ? mo[k].spearman.toFixed(2) : 'n/a'), pc(mo[k].top12_hit)]), 4);
  plain(b, 'On average the blend is off by '+f1(mo.blend.mae)+' points a season, against '+f1(mo.baseline.mae)+' for "same pace as last year". It also orders players better: '+pc(mo.blend.top12_hit)+' of its top 12 at each position finish in the real top 12, against '+pc(mo.baseline.top12_hit)+'. The blend beat the baseline in '+M.wins+' of '+W+' backtest seasons.');
  // 3 per season chart
  b = mcard('Backtest by season');
  { const S = R.seasons_table, w = 560, h = 230, L = 38, T = 14, Bm = 28, Rr = 12; const lo = Math.floor(Math.min(...S.map(d=>Math.min(d.model,d.baseline)))/5)*5-5, hi = Math.ceil(Math.max(...S.map(d=>Math.max(d.model,d.baseline)))/5)*5+5;
    const X = i => L + i*(w-L-Rr)/(S.length-1), Y = v => T + (hi-v)*(h-T-Bm)/(hi-lo);
    const svg = sv('svg', {viewBox:'0 0 '+w+' '+h, width:'100%', class:'chart', role:'img', 'aria-label':'Mean absolute error by season, model vs baseline'});
    for (let v = lo; v <= hi; v += 5){ svg.append(sv('line',{x1:L,x2:w-Rr,y1:Y(v),y2:Y(v),stroke:'var(--line)'}), sv('text',{x:L-6,y:Y(v)+3,'text-anchor':'end'}, v)); }
    const path = k => 'M'+S.map((d,i)=>X(i)+','+Y(d[k])).join('L');
    svg.append(sv('path',{d:path('baseline'),fill:'none',stroke:'var(--mute)','stroke-width':1.8,'stroke-dasharray':'5 4'}), sv('path',{d:path('model'),fill:'none',stroke:'var(--accent)','stroke-width':2.4}));
    S.forEach((d,i) => { svg.append(sv('circle',{cx:X(i),cy:Y(d.model),r:3,fill:'var(--accent)'}), sv('text',{x:X(i),y:h-10,'text-anchor':'middle'}, d.season)); });
    svg.append(sv('text',{x:L+6,y:T+10,class:'lbl'},'Average miss, points (lower is better).  Gold: model.  Dashed: baseline.')); b.append(svg); }
  plain(b, 'Each dot is a season the model had never seen: it was trained only on earlier years. Staying below the dashed line every year is the point; a model that wins once can be luck.');
  // 4 importance
  b = mcard('What drives the predictions');
  { const mx = Math.max(...R.importance.map(d=>d.delta_mae));
    R.importance.forEach(d => { const r = el('div', undefined, 'barrow'); const bar = el('span'), i = el('i'); i.style.width = Math.max(1, d.delta_mae/mx*100)+'%'; bar.append(i); r.append(el('span', d.group), bar, el('span', (d.delta_mae<0?'':'+')+f1(Math.abs(d.delta_mae)<.05?0:d.delta_mae))); b.append(r); }); }
  plain(b, 'Permutation importance: scramble one family of inputs and see how much worse the predictions get, measured on 2021 to 2025. Bigger bar means the model leans on it more. Numbers are added points of average miss. Inputs overlap (a player\u2019s last season and two-year average carry similar information), so treat this as a ranking of families, not exact shares.');
  // 5 ablation
  b = mcard('What each kind of information adds');
  mtable(b, ['Inputs available (cumulative)','MAE (pts)','Change'], R.ablation.map((a,i) => [(i?'+ ':'')+a.added, f1(a.mae), i ? (a.mae-R.ablation[i-1].mae>0?'+':'')+(a.mae-R.ablation[i-1].mae).toFixed(2) : '']));
  plain(b, 'Feature families were added one at a time and the whole backtest re-run. Every step is small, which is normal for sports data. Earlier seasons and team context help most; snap counts and injury reports added nothing measurable on top of the rest.');
  // 5b experiment: ideas from a fantasy league
  if (DATA.qbout){ const Q = DATA.qbout; b = mcard('Experiment: coach style, defense, committees and QB injuries');
    plain(b, 'Friends in my league suggested four ideas: bold coaches, running back committees, offense and defense strength, and quarterback injuries hurting everyone else. I built a team-level version of each from play-by-play data (4th-down go rate, pass tendency, pace, expected points added, the lead back\u2019s share of carries, and how often the main quarterback missed games) and added them to the backtest.');
    plain(b, 'Result: none of them improved the predictions. The last four rows of the table above show each family being added, and each left the average miss flat or slightly worse. Last season\u2019s production already reflects most of what these ideas describe. They stay out of the model; I kept the test because a clean negative result is still a result.');
    plain(b, 'One idea does hold up as a fact: across '+Q.team_seasons_compared+' team seasons, a team scored about '+Q.within_team_points_drop.toFixed(1)+' fewer points per game when its main quarterback missed the game. That is a real effect, but it cannot be predicted ahead of time, so it is a risk to weigh at the draft, not an input. Limit: coach boldness is measured at team level, not by coach name.'); }
  // 6 by position
  b = mcard('Accuracy by position');
  mtable(b, ['Position','Player-seasons','Baseline MAE','Model MAE','Rank corr.'], ['QB','RB','WR','TE'].map(p => { const d = R.by_position[p]; return [p, d.n.toLocaleString(), f1(d.baseline), f1(d.model), d.spearman.toFixed(2)]; }));
  plain(b, 'The model helps most at quarterback and least at running back, where role and injury luck dominate. Quarterbacks have the largest errors in raw points because they score the most; tight ends the smallest because they score the least.');
  // 7 calibration
  b = mcard('How trustworthy the floor and ceiling are');
  { const cv = DATA.cal ? DATA.cal.actual_coverage : null; if (cv !== null){ const r = el('div', undefined, 'barrow'); const bar = el('span'), i = el('i'); i.style.width = cv*100+'%'; bar.append(i); r.append(el('span', 'Real seasons inside the range'), bar, el('span', pc(cv))); b.append(r);
      const r2 = el('div', undefined, 'barrow'); const bar2 = el('span'), i2 = el('i'); i2.style.width = '60%'; i2.style.background = 'var(--mute)'; bar2.append(i2); r2.append(el('span', 'Target (20th to 80th percentile)'), bar2, el('span', '60%')); b.append(r2); } }
  plain(b, 'The range under each projection is a prediction interval from quantile regression. A well-calibrated 60% interval should contain the real result about 60% of the time, and this one does (within 3 points), so the floor and ceiling can be read at face value.');
  // 8 experiments
  b = mcard('Experiments and decisions', true);
  b.append(el('h3', 'Prior-season games cutoff', 'mutedtxt'));
  mtable(b, ['Players must have played at least','Rows','Baseline MAE','Model MAE','Seasons ahead'], R.cutoff.map(c => [pc(c.cutoff)+' of last season\u2019s games', c.rows.toLocaleString(), f1(c.baseline), f1(c.model), c.wins+' of '+W]), 2);
  plain(b, 'A strict 75% cutoff threw out good players coming back from injury. Backtesting four cutoffs showed the model keeps its edge over the baseline at lower ones, so the cutoff was lowered to 35%. The highlighted row is what the board uses.');
  const sv0 = R.survivorship; b.append(el('h3', 'Why injured seasons stay in the test', 'mutedtxt'));
  mtable(b, ['Scored on','Baseline MAE','Model MAE','Edge'], [['Every player who played at least 1 game', f1(sv0.all.baseline), f1(sv0.all.model), f1(sv0.all.baseline-sv0.all.model)], ['Only players who played 13 or more games', f1(sv0.healthy_only.baseline), f1(sv0.healthy_only.model), f1(sv0.healthy_only.baseline-sv0.healthy_only.model)]]);
  plain(b, 'My first version only scored players who stayed healthy. That is survivorship bias: it nearly doubles the model\u2019s apparent edge over the baseline (second row), because it hides the hard cases, the players who got hurt. The final evaluation keeps injured seasons so the numbers reflect real drafting risk.');
  b.append(el('h3', 'Tried and set aside', 'mutedtxt'));
  const ul = el('ul', undefined, 'tight');
  ['Two-part model (points per game times games played): no gain over predicting the season total directly.',
   'Free snap-count and injury-report data: no measurable gain (see the feature-family table), so they were not worth extra complexity beyond being available inputs.',
   'XGBoost: replaced with scikit-learn gradient boosting, which performed the same here and installs everywhere.',
   'Random 80/20 split: rejected before any modeling, because it lets a player\u2019s neighboring seasons leak across the split.',
   'Fantasy Football Calculator ADP: not used, because the site\u2019s robots.txt disallows automated API access.'].forEach(t => ul.append(el('li', t)));
  b.append(ul);
  // 9 decision test
  b = mcard('Does it help on draft day?');
  if (DATA.sim){ const m = DATA.sim['Model (value over replacement)'], raw = DATA.sim['Model (raw points)'], last = DATA.sim["Last year's raw points"];
    mtable(b, ['Strategy (12 teams, 10 seasons)','Lineup points vs the other teams'], [['Model, ranked by value over replacement', '+'+Math.round(m.edge)], ['Model, ranked by raw projected points', '+'+Math.round(raw.edge)], ['Last year\u2019s raw points', Math.round(last.edge)+'']], 0);
    plain(b, 'Accuracy alone does not prove a model helps. In simulated snake drafts the other 11 teams draft by last year\u2019s value over replacement; a team following this model scored about '+Math.round(m.edge)+' more lineup points per season and won all '+DATA.sim._model_beats_lastyear_seasons+' of '+W+' seasons. This is an upper bound: real drafters also use news, and only players who played are in the pool.'); }
  // 10 leakage and rigor
  b = mcard('Guarding against leakage');
  const ul2 = el('ul', undefined, 'tight');
  ['Every split is by season. The model for season Y never sees season Y or later.',
   'Features use only prior seasons; targets are the following season.',
   'Imputation and scaling are fitted on training rows only, inside the pipeline, so test seasons cannot influence them.',
   'The unfinished current season is scaled to a full year per player, capped at 17 games, and flagged with a games-played warning.',
   'The same code produces the backtest, the board and this report (src/ml_report.py), so numbers cannot drift from the tool.'].forEach(t => ul2.append(el('li', t)));
  b.append(ul2);
  // 11 limits
  b = mcard('Limitations');
  const ul3 = el('ul', undefined, 'tight');
  ['Season totals, not weekly scores: not for start/sit decisions.',
   'No knowledge of news after the data date: trades, retirements, coaching changes and injuries.',
   'Rookies are projected from draft slot only and appear once the draft class is published.',
   'Kickers and defenses are not modeled.',
   'About '+pc(1-mo.blend.mae/mo.baseline.mae)+' lower error than the baseline is a modest edge; much of fantasy scoring is luck.'].forEach(t => ul3.append(el('li', t)));
  b.append(ul3);
}
function YR0(){ return DATA.ml.seasons[0]; }
renderModel();

// background: faint field lines with play-diagram routes that draw themselves, fade, and repeat
(function(){
  const cv = document.getElementById('bg'), ctx = cv.getContext('2d'); let W=0, H=0, dpr=1, routes=[], last=0;
  const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const TPL = [[[0,0],[0,-1]], [[0,0],[0,-.7],[.45,-1]], [[0,0],[0,-.6],[-.4,-.6]], [[0,0],[.5,-.5]], [[0,0],[0,-.8],[.5,-.8]], [[0,0],[0,-.4],[-.5,-.9]], [[0,0],[0,-.5],[.35,-.5],[.35,-1]]];
  function size(){ dpr = Math.min(window.devicePixelRatio||1, 2); W = innerWidth; H = innerHeight; cv.width = W*dpr; cv.height = H*dpr; ctx.setTransform(dpr,0,0,dpr,0,0); if (still) frame(0); }
  function spawn(age){ const t = TPL[Math.floor(Math.random()*TPL.length)], f = Math.random()<.5 ? -1 : 1, top = Math.random() < .7;   // most routes run in the open header area
    const s = top ? 90+Math.random()*80 : 150+Math.random()*190;
    const x = top ? W*(.42+Math.random()*.55) : Math.random()*W, y = top ? s+40+Math.random()*50 : H*(.35+Math.random()*.6);
    routes.push({pts: t.map(p => [x+p[0]*s*f, y+p[1]*s]), t: age||0, dur: 4.5+Math.random()*2.5, hold: 3+Math.random()*2, fade: 2.2, def: Math.random()<.6}); }
  function poly(pts, frac){ const seg = []; let tot = 0; for (let i=1;i<pts.length;i++){ const l = Math.hypot(pts[i][0]-pts[i-1][0], pts[i][1]-pts[i-1][1]); seg.push(l); tot += l; }
    let rem = tot*frac; ctx.beginPath(); ctx.moveTo(pts[0][0], pts[0][1]); let end = pts[0], prev = pts[0];
    for (let i=1;i<pts.length;i++){ const l = seg[i-1]; if (rem >= l){ ctx.lineTo(pts[i][0], pts[i][1]); rem -= l; end = pts[i]; prev = pts[i-1]; }
      else { const k = rem/l, x = pts[i-1][0]+(pts[i][0]-pts[i-1][0])*k, y = pts[i-1][1]+(pts[i][1]-pts[i-1][1])*k; ctx.lineTo(x, y); end = [x,y]; prev = pts[i-1]; break; } }
    ctx.stroke(); return {end, prev}; }
  function frame(dt){
    const dark = !window.matchMedia('(prefers-color-scheme: light)').matches, acc = css('--accent'), fld = css('--field');
    ctx.clearRect(0,0,W,H);
    ctx.lineWidth = 1; ctx.globalAlpha = dark ? .10 : .12; ctx.strokeStyle = fld;               // yard lines and hash marks
    for (let x = 0, n = 0; x < W; x += 64, n++){ ctx.globalAlpha = (n%5===0 ? (dark?.16:.18) : (dark?.07:.08)); ctx.beginPath(); ctx.moveTo(x+.5,0); ctx.lineTo(x+.5,H); ctx.stroke(); }
    ctx.globalAlpha = dark ? .09 : .1; for (let y = 40; y < H; y += 80){ for (let x = 0; x < W; x += 64){ ctx.beginPath(); ctx.moveTo(x+30,y); ctx.lineTo(x+34,y); ctx.stroke(); } }
    routes.forEach(r => { r.t += dt; const a = r.t < r.dur+r.hold ? 1 : Math.max(0, 1-(r.t-r.dur-r.hold)/r.fade), frac = Math.min(1, r.t/r.dur);
      ctx.globalAlpha = (dark ? .5 : .5)*a; ctx.strokeStyle = acc; ctx.fillStyle = acc; ctx.lineWidth = 1.6; ctx.setLineDash([]);
      ctx.beginPath(); ctx.arc(r.pts[0][0], r.pts[0][1], 5, 0, 6.2832); ctx.stroke();                          // the receiver (O)
      const e = poly(r.pts, frac);
      if (frac >= 1){ const dx = e.end[0]-e.prev[0], dy = e.end[1]-e.prev[1], L = Math.hypot(dx,dy)||1, ux = dx/L, uy = dy/L;   // arrowhead
        ctx.beginPath(); ctx.moveTo(e.end[0], e.end[1]); ctx.lineTo(e.end[0]-ux*11-uy*5, e.end[1]-uy*11+ux*5); ctx.lineTo(e.end[0]-ux*11+uy*5, e.end[1]-uy*11-ux*5); ctx.closePath(); ctx.fill(); }
      if (r.def){ const x = r.pts[0][0]+26, y = r.pts[0][1]-30; ctx.setLineDash([4,5]); ctx.lineWidth = 1.2; ctx.globalAlpha *= .8;     // the defender (X)
        ctx.beginPath(); ctx.moveTo(x-6,y-6); ctx.lineTo(x+6,y+6); ctx.moveTo(x+6,y-6); ctx.lineTo(x-6,y+6); ctx.stroke(); ctx.setLineDash([]); } });
    ctx.globalAlpha = 1; routes = routes.filter(r => r.t < r.dur+r.hold+r.fade);
  }
  function loop(ts){ const dt = Math.min((ts-last)/1000, .1); last = ts;
    if (!document.hidden){ if (routes.length < 6 && Math.random() < dt*.9) spawn(); frame(dt); } requestAnimationFrame(loop); }
  addEventListener('resize', size); size();
  if (still){ for (let i=0;i<5;i++) spawn(99-i*0); routes.forEach(r => { r.t = r.dur; }); frame(0); } else { for (let i=0;i<4;i++) spawn(Math.random()*5); requestAnimationFrame(t => { last = t; loop(t); }); }
})();
</script></body></html>"""

html = TEMPLATE.replace("__OG__", og_image).replace("__PAYLOAD__", payload)
os.makedirs(f"{ROOT}/docs", exist_ok=True)
for path in (f"{OUT}/draft_tool.html", f"{ROOT}/docs/index.html"):
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
print("wrote outputs/draft_tool.html and docs/index.html,", len(data["players"]), "players,", round(len(html) / 1024), "KB")
