# T20 Franchise Cricket Analytics

Ball-by-ball analytics for franchise GMs, coaches, scouts, and analysts. Organized by franchise department: auction valuation and walk-away bid ceilings, match-day MILP bowling plans and dugout win probability, 24-hour post-match execution reviews, and WPL domestic scouting.

Three datasets feed the system:
- **Metrics & ball-by-ball archive:** 5,550+ men's T20 matches (1.28M deliveries, IPL 2008–2026 plus internationals, SMAT, T20 Blast, BBL, CPL, MLC, and other leagues; no SA20, PSL, BPL or LPL) plus 54,976 Women's T20 deliveries (WPL 2023–2026 & Indian domestic T20).
- **Franchise decision pillars:** 802 historical IPL auction sales (2020–2027), 367 IPL matches (2022–2026) for MILP bowling optimization & Home-7 venue fit, and leave-match-out IPL 2026 spell attribution tables.
- **Tactics sandbox (2020–2024):** ~459,000 deliveries with line, length, shot, and control tags across IPL plus seven leagues.

**Live app: [t20-cricket-analytics.streamlit.app](https://t20-cricket-analytics.streamlit.app/)**. Season tables and per-ball explorer data refresh daily.

## The War Room App

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

The hosted app runs on derived tables in `outputs/` and `app/data/` (including lightweight `app/data/pillars/` CSVs), installing only `app/requirements.txt`. Locally the explorers read `app/data/balls.parquet`; on Streamlit Community Cloud they fetch the daily copy published to the `data` GitHub Release.

| Department | Page | What it does |
|---|---|---|
| **Front page** | Cheat sheets | One card per batter (158), bowler (289) or ground (55): ranks since 2022, splits by bowling type, phase and batting hand, last 10 matches, and a plan line for players backtested on later matches (68% of "bowl this" picks for batters held up, 94% of "see off" and 68% of "attack" picks for bowlers). Built by `metrics/cheat_sheets.py` |
| **GM & Auction** | Auction war room | Match Involvement × Archetype WAR, walk-forward pricing backtest (`r = 0.640`, `74.7%` band coverage), cheap substitutes, walk-away bid ceilings, 300-run Big Stack Monte Carlo, and 1-page printable GM brief |
| **GM & Auction** | Player value | Season-by-season RAA, WAA, Impact, Adjusted Impact, and WPA across 14 leagues (Batting, Bowling, All-rounders) |
| **GM & Auction** | Role & replacement scout | Phase specialists (PP, Middle, Death) and statistical replacement discovery by normalized role profile |
| **GM & Auction** | Compare players | Side-by-side career, recent 3-year form, and season trajectories for up to five players |
| **GM & Auction** | WPL scouting watchlist | Uncapped & capped Indian domestic Women's T20 batting and bowling watchlists with tier-by-phase baselines |
| **Match Day & Tactics** | Tactical MILP & Home-7 | Exact `scipy.optimize.milp` 20-over bowling rotations (`+15.7–26.4` runs saved vs naive templates), 40 dynamic entry-point float rules, 13-venue match-bootstrap dew shifts, Home-7 fit, and 1-page printable match brief |
| **Match Day & Tactics** | Opposition match pack | Pre-fill an opponent's recent XI, inspect Batters × Bowling-Style RAA/100 heatmaps, and export a 1-page HTML match brief |
| **Match Day & Tactics** | Venue & conditions | Ground par, 1st vs 2nd innings scoring, pace vs spin economy & wickets by phase, and pitch maps |
| **Match Day & Tactics** | 20-over bowling planner | Interactive 20-over allocation workbench over ball-by-ball matchup profiles |
| **Match Day & Tactics** | Post-match review card | Leave-match-out 3-way spell attribution (`Actual − Planned EV == Execution Cost + Variance/Batting`), turning-point WPA audit, and 1-page printable review card |
| **Match Day & Tactics** | Dugout win-prob & par | Live 20-over scenario engine with calibrated DL Pro resource curve (proportional low-par scaling) and late-chase logistic blend |
| **Explorers** | Batter & Bowler explorers | Ball-by-ball filterable dashboards with RAA/WAA/Impact/WPA rankings, pitch maps, wagon wheels, and catch maps |
| **Explorers** | Stat builder | Custom multi-dimensional query builder across phase, bowler style, length, line, variation, innings, and league |
| **Tactical Sandbox (2020–24)** | Plan for a batter / Use a bowler / Who bats next | Interactive field-setting tool, length/line matchup advice, and batting-order heuristic |
| **Research & Validation** | Impact Player study & Methods | Observational DiD study across 2,017 matches, holdout calibration (`0.811` AUC, `0.0034` ECE), and delivery-level `t20basics` primer cross-check |

## Start here (no code needed)

| You are… | Open |
|---|---|
| Anyone | [The live app](https://t20-cricket-analytics.streamlit.app/): batter plans, bowler use, who bats next, player value and comparison across 11 leagues |
| A coach planning for a batter | [The live app](https://t20-cricket-analytics.streamlit.app/), Plan for a batter → Field plan: weak zones, scoring map and a bowl-here, field-there plan for 77 batters, seen from the bowler's end |
| A franchise analyst or GM | [What the Impact Player rule changed](https://jagadish-alavala.github.io/t20-cricket-analytics/stories/impact_player.html): IPL against control leagues, 2019–2026 |
| A scout | `scouting_app/`: Streamlit leaderboards, player inspector and a line-and-length matrix |

## Questions it answers

| Question in the room | Module | Output |
|---|---|---|
| How do we bowl to him, and where do the fielders go? | `tactics/field_plan.py`, `build_field_tool.py` | `outputs/field_setting_tool.html` |
| Which bowler type troubles him, in which phase, on which length? | `core/matchup_engine.py`, `tactics/zone_matchup.py` | `matchup_batter_vs_kind_phase.csv`, `zone_batter_length.csv`, `zone_batter_line.csv` |
| Who walks in next, and which bowler should he target? | `tactics/order_optimizer_v2.py`, `entry_points.py` | `entry_batters.csv`, `entry_bowlers.csv` |
| Where does each batter add value: powerplay, middle or death? | `tactics/phase_profile.py` | `batter_phase_profile.csv` |
| Who adds runs and wins, adjusted for match situation? | `metrics/t20_metrics.py`, `t20_report.py` | player-season Impact, RAA, WAA and WPA for every IPL season since 2008 |
| Which value metric can we trust? | `player_value/` | `outputs/Impact_Analytics_Findings.docx` |
| Did a rule change alter how teams play? | `metrics/impact_player.py` | `stories/impact_player.html` |

```
core/          shared loader, match-state features, expected runs, DL resource, phase par
tactics/       match-day decisions: matchups, field plans, entry points, batting order
app/           the Streamlit app (match day, player value, research)
scouting_app/  ball-level scouting app and the RAAR model behind it
metrics/       contextual player value (par, Impact, RAA/WAA, WPA) and the Impact Player study
player_value/  which impact metrics hold up: validity and repeatability tests
stories/       written-up studies
outputs/       generated tables, the field tool, charts and documents
```

---

## tactics/: match-day decisions

A connected system, where each piece feeds the next.

- **`zone_matchup.py` and `core/matchup_engine.py`:** batter weaknesses by bowler type, phase, line and length. Control % is the main signal. A batter's zone control edge repeats year to year at r = 0.63, the most stable trait measured here. The engine recovers known matchups from data alone: Dhoni weak against spin, Klaasen strong against spin, Williamson slower against pace.
- **`phase_profile.py`:** where each batter adds value by phase.
- **`entry_points.py`:** the over and wickets-down at which each batter usually arrives, and each bowler's phase window and typical first over.
- **`order_optimizer_v2.py`:** given the match state and the bowlers with overs left, it ranks the batters still to come and names the bowler each should target. Treat it as advice, not an optimum: a captain's counterfactual can't be validated.
- **`field_plan.py` and `build_field_tool.py`:** turn a batter's weak zones and scoring map into a bowl-here, field-there plan. The interactive version also has an optional catch map of dismissals.

Run order: `core/matchup_engine.py`, then `phase_profile.py`, `zone_matchup.py`, `entry_points.py`, `build_field_tool.py`, `order_optimizer_v2.py`.

## scouting_app/: player scouting

- **`raar_model.py`:** builds RAAR (runs above average, risk-adjusted) on LightGBM expected-runs and wicket models with match context: phase, wickets in hand, required rate and balls faced.
- **`evaluate_raar_model.py`:** tests the model on a rolling origin (train up to year N, test on year N+1) and measures how much shrinkage moves the rankings.
- **`app.py`:** the Streamlit front end, with batting and bowling leaderboards, a player inspector (against pace and spin, by phase, by scoring area) and a line-and-length matrix (wicket %, economy, risk against reward, best deliveries).

## metrics/: contextual player value

The metric definitions come from Himanish Ganjoo, *[T20 Metrics: A Primer](https://hganjoo.github.io/t20basics/)*. The implementation and the fits are my own, on this data.
- **Par scores:** nested shrinkage by league, season and ground.
- **Run curve:** a Duckworth-Lewis Pro run-production curve.
- **Impact:** the change in projected total per ball.
- **RAA and WAA:** runs and wickets above average, against xgboost baselines.
- **Win probability:** P = rⁿ/(1+rⁿ) from the DL score ratio, then win probability added (WPA) and leverage.

The implementation agrees with the primer's published IPL 2026 tables: WPA correlation 0.997, and RAA within about one run per 100 balls.

| Script | Purpose |
|---|---|
| `t20_metrics.py` | Builds every metric into the database |
| `t20_report.py` | Batting and bowling reports by date range, league or player-season |
| `t20_validate.py` | Checks against the primer's worked examples and published tables |
| `ball_tags.py` | Tags every ball from the commentary: length, line, footwork, shot type, delivery variation, shot area and dismissal type (99% agreement with Cricket Australia's own length and line fields), plus control, over/round the wicket and in-the-air where CA records them. Adds back the wides the metrics drop, so bowling figures match the official ones. Writes the explorers' per-ball table |
| `impact_player.py` | Difference in differences: IPL against the T20 Blast and CPL, with SMAT as an on/off case, bootstrapped over matches |

**Impact Player finding:** IPL top orders got faster (top-3 RAA up about 7 per 100 balls relative to the control leagues) but not more valuable: there was no change in WPA.

## player_value/: which metrics hold up

The headline result is a negative one: simpler metrics beat sophisticated ones on the tests that matter.
- The expected-runs model comes within 3–4% MAE of a commercial vendor's model (18.8 against 18.3).
- The DL power-law win probability beat a LightGBM classifier out of sample (AUC 0.857 against 0.76).
- Six impact metrics were judged on whether they predict winning and whether players repeat them. RAA against a simple over-by-over baseline won both.

The full write-up is `outputs/Impact_Analytics_Findings.docx`.

---

## Honesty notes

- I don't build individual batter-against-bowler matchups: the median pair has only 5 balls. Everything is at bowler-type level.
- Matchup edges are reliable at spell or season level, not for predicting a single delivery.
- The order optimizer and field plans are advisory heuristics, and all their inputs are exposed.

## Data and running it

No raw data and no data-collection code are in this repository. `outputs/` holds derived, aggregated tables only.

```bash
pip install -r requirements.txt

# tactics, player_value: folder with t20_2020.csv … t20_2024.csv
export T20_DATA=/path/to/data
python tactics/zone_matchup.py

# scouting app
cd scouting_app && T20_BBB=/path/to/t20_bbb.csv python raar_model.py && streamlit run app.py

# metrics: local SQLite database of ball-by-ball commentary
export CRICKET_DB=/path/to/cricket.db
python metrics/t20_metrics.py
python metrics/t20_report.py --seasons --league IPL --min-balls 100
python metrics/impact_player.py
```

## Keeping the data up to date

`update_data.sh` rebuilds the app's data from the local database: the player-season tables
(`metrics/export_seasons.py`) and the per-ball explorer table (`metrics/ball_tags.py`). It takes about a
minute. Run it after the database refresh and `t20_metrics.py`:

```bash
CRICKET_DB=/path/to/cricket.db ./update_data.sh
```

The running app picks up the new files by itself, because its cache is keyed to each file's modification
time, so it doesn't need a restart. Files are written to a temporary name and swapped in, so the app never
reads a half-written file. The Impact Player study's tables are a dated study (November 2026) and are not
refreshed.

After a refresh, the script commits and pushes the two season tables to GitHub (only those two files, so
nothing else in the folder is swept in), which keeps the hosted app current. It also replaces the per-ball file on the `data` release, which the hosted
explorers download.
Set `PUSH=0` to skip publishing.

## Credits

- **Metric definitions:** Himanish Ganjoo, *[T20 Metrics: A Primer](https://hganjoo.github.io/t20basics/)*.
- **Data for the metrics:**
  - BCCI (bcci.tv);
  - Cricket Australia (cricket.com.au);
  - Cricsheet ([cricsheet.org](https://cricsheet.org), ODC-BY) for IPL 2008–2011;
  - Wikidata (CC0) for player names.
- **Author:** Jagadish Alavala.
