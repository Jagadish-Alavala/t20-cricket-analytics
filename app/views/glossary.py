import pandas as pd
import streamlit as st
from lib import GOOD, MUTED, WARN, balls_path, data, footer, header, tiles

header(
    "Metrics guide",
    "Every number in this app explained in plain cricket terms — what it measures, a match example, "
    "and what counts as a good season for coaches, players, and fans.",
    eyebrow="Plain-English glossary",
)

tiles(
    [
        ("RAA (Runs Above Average)", "Runs vs average", "Did you outscore or out-bowl the average player in that same spot?", None, None),
        ("Impact & Adj. Impact", "Runs + wicket value", "Credits runs scored/saved AND the cost of wickets lost or taken.", None, None),
        ("WPA (Win Prob. Added)", "Wins added", "A sum of +1.0 means 100 percentage points of estimated change.", None, None),
        ("Avg Leverage", "Match pressure", "How much one ball can swing the win odds — higher in tight finishes.", None, None),
    ],
    min_w=190,
)


def _metric_card(title, badge, plain, bat_bowl, example, good_num):
    with st.container(border=True):
        st.markdown(f"#### {title} &nbsp; <span style='font-size:0.8rem;color:{MUTED};font-weight:500'>{badge}</span>", unsafe_allow_html=True)
        st.markdown(f"**In plain English:** {plain}")
        st.markdown(f"**Batting vs bowling:** {bat_bowl}")
        st.markdown(f"**Cricket example:** {example}")
        if title.startswith("Ground Par"):
            st.markdown(good_num)


tab_core, tab_bench, tab_ctx, tab_exp = st.tabs([
    "Core value metrics",
    "What is a good number?",
    "How situation & par work",
    "Match-day & explorer stats",
])

with tab_core:
    st.caption(
        "RAA and WAA compare non-wide attempts against a pooled baseline for the match "
        "situation (overs left, wickets down, ground scoring rate, and 1st vs 2nd innings). Positive is always better — "
        "both for batters and for bowlers. Use the live percentiles in the next tab for benchmarks."
    )

    _metric_card(
        "RAA — Runs Above Average",
        "Core scoring / run-saving metric",
        "How many more runs a batter scored (or a bowler saved) than an average T20 player facing the exact same balls left, wickets lost, ground par, and innings.",
        "Positive is good for both. **Batters** earn positive RAA by scoring faster than expected off the bat; **bowlers** earn positive RAA by conceding fewer runs than expected.",
        "Hitting 28 off 12 balls at 5 down in the 18th over on a 165-par pitch earns far more RAA than 28 off 22 balls in the powerplay on a 210-par road.",
        "**Per 100 balls (`RAA/100`):** `0` is average, `+10` is strong, `+20`+ is elite. **Season total (`RAA`):** `+20`+ is a solid season, `+50`+ is All-Star level (IPL, 120+ balls).",
    )

    _metric_card(
        "WAA — Wickets Above Average",
        "Wicket preservation / wicket taking",
        "How many wickets a batter avoided losing — or how many wickets a bowler took — compared with an average player in the same match situations.",
        "**Batters:** wickets *kept* (`expected dismissals − actual outs`), including non-striker run-outs against the batter who was out. **Bowlers:** wickets *taken* above expected (excluding run-outs).",
        "A batter who scores at a normal rate across 250 balls while getting out only 4 times when an average batter in those situations would get out 8 times has `+4.0 WAA`.",
        "**Batters:** `+1.5` to `+4.0` per season is steady; `+5.0`+ shows rare wicket preservation. **Bowlers:** `+1.5`+ is strong; `+3.5`+ is elite wicket-taking (IPL, 120+ balls).",
    )

    _metric_card(
        "Impact",
        "Change in projected total",
        "Team Impact equals runs on the event plus the change in expected remaining runs. The latter includes ball cost and wicket cost.",
        "**Batters:** team runs plus the change in remaining resources, charging any run-out wicket cost to the batter actually dismissed. **Bowlers:** runs prevented plus the projected-total drop from taking wickets (excluding run-outs).",
        "If losing a wicket drops the team's projected total by 12 runs, then a batter who hits `18 off 9` and gets out adds `18 − 12 = +6` Impact (minus the ball cost). Staying not out keeps that 12-run wicket value intact.",
        "**Season total:** `+25`+ for batters and `+50`+ for bowlers is very good; `+55`+ (bat) and `+80`+ (bowl) puts a player in the IPL top 10%. **`Impact/100`:** `+12`+ (bat) / `+20`+ (bowl) is strong.",
    )

    _metric_card(
        "Adjusted Impact (`Adj. Impact / 100`)",
        "Opponent-adjusted Impact per 100 balls",
        "Adjusts Impact for *who* you faced. Scoring quickly against elite death bowlers earns extra credit; conceding runs to elite hitters is penalized less than getting hit by tailenders.",
        "Measured per 100 balls for both batters and bowlers, with small-sample shrinkage toward zero so a 10-ball cameo against one star bowler doesn't swing a rating wildly.",
        "Two batters both have `+15 Impact/100`. Batter A faced Jasprit Bumrah and Rashid Khan; Batter B mostly faced 5th and 6th bowlers. Batter A gets a higher Adjusted Impact.",
        "**`Adj. Impact / 100`:** `0` is average; `+14`+ (bat) / `+25`+ (bowl) is top-quarter IPL quality; `+26`+ (bat) / `+35`+ (bowl) is elite.",
    )

    _metric_card(
        "WPA — Win Probability Added",
        "Change in model probability",
        "Measures how much each delivery shifted the model estimate of the team's probability of winning the match (from `0%` to `100%`), summed over a spell, innings, or season.",
        "Positive is always good for your team. **Batters** earn positive WPA when their batting raises the batting side's win odds; **bowlers** earn positive WPA when they push the batting side's win odds down.",
        "A boundary moving the model from 30% to 42% gives the batting team +0.12 WPA. A season sum cannot establish the result with a different player.",
        "**Single match:** `+0.15` to `+0.30` is match-shaping; `+0.50`+ is a match-winning masterclass. **Season total:** `+0.30` to `+0.50` is strong, `+0.75`+ is MVP territory, and `+1.00` means 100 percentage points of cumulative probability change.",
    )

    _metric_card(
        "Avg Leverage",
        "Pressure / stakes of the balls faced or bowled",
        "Shows how big the moment was: the swing in win probability between the best normal outcome (a six) and the worst normal outcome (a wicket) on that ball.",
        "Same scale (`0.00` to `1.00`) for batters and bowlers. A `0.15` leverage ball means a 15 percentage-point gap in win odds between a six and a wicket. It measures **pressure faced**, not performance.",
        "Over 2 of a 1st innings on a standard pitch has low leverage (`~0.06`–`0.09`). Over 19 of a tight chase with 15 needed off 10 balls has huge leverage (`0.25`+).",
        "**Season average (`Avg Leverage`):** `~0.115` is typical in IPL. Below `0.10` means mostly low-pressure overs; `0.13`–`0.14`+ means a player regularly bats or bowls in high-stakes crunch moments.",
    )

    with st.container(border=True):
        st.markdown("#### Rate vs Volume (`/100` vs Season Total) & Wides")
        st.markdown(
            "- **Season totals (`RAA`, `Impact`, `WPA`)** reward both skill *and* workload — an opener who plays 14 matches can pile up more total wins than a part-timer.\n"
            "- **Per-100-balls rates (`RAA/100`, `Impact/100`, `Adj. Impact/100`, `WPA/100`)** put a 150-ball finisher and a 450-ball opener on the same scale.\n"
            "- **Wides** affect team Impact, team WPA, scores and economy. Player model totals exclude wides. WPA rates use non-wide balls with valid win probabilities."
        )

with tab_bench:
    st.caption(
        "Live season benchmarks computed directly from the app's player-season tables (minimum 120 balls in a season — "
        "roughly 5+ full matches for a regular)."
    )
    b1, b2 = st.columns([1.2, 1.5])
    disc = b1.radio("Discipline", ["Batting", "Bowling"], horizontal=True, key="bench_disc")
    scope = b2.radio("Benchmark pool", ["IPL (120+ balls)", "All available competitions (120+ balls)"], horizontal=True, key="bench_scope")

    df_b = data("batting_seasons.csv" if disc == "Batting" else "bowling_seasons.csv")
    pool = df_b[df_b.balls >= 120]
    if scope.startswith("IPL"):
        pool = pool[pool.league == "IPL"]

    bench_specs = [
        ("WPA", "wpa", "%+.2f", "Cumulative modelled change in win probability"),
        ("WPA / 100", "wpa_100", "%+.2f", "Probability change per 100 valid balls"),
        ("RAA", "raa", "%+.1f", "Total runs above average (bat) or saved (bowl)"),
        ("RAA / 100", "raa_100", "%+.1f", "Runs above average per 100 balls"),
        ("WAA", "waa", "%+.2f", "Wickets kept (bat) or taken (bowl) above average"),
        ("Impact", "impact", "%+.1f", "Change in projected score"),
        ("Impact / 100", "impact_100", "%+.1f", "Impact per 100 balls"),
        ("Adj. Impact / 100", "adj_impact_100", "%+.1f", "Opponent-adjusted Impact per 100 balls"),
        ("Avg Leverage", "avg_leverage", "%.3f", "Average win-probability stakes per ball (pressure)"),
    ]
    rows = []
    for label, col, fmt_s, desc in bench_specs:
        if col not in pool.columns or pool[col].dropna().empty:
            continue
        q = pool[col].quantile([0.25, 0.50, 0.75, 0.90])
        rows.append({
            "Metric": label,
            "Below avg (25th %)": fmt_s % q.loc[0.25],
            "Typical regular (50th %)": fmt_s % q.loc[0.50],
            "Good / Top quarter (75th %)": fmt_s % q.loc[0.75],
            "Elite / Top 10% (90th %)": fmt_s % q.loc[0.90],
            "What it tells you": desc,
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(f"Based on {len(pool):,} {disc.lower()} player-seasons ({scope}).")

    st.caption("Use the selected distribution to judge the player. Percentiles depend on league, role and workload.")

with tab_ctx:
    _metric_card(
        "Ground Par Score",
        "Context baseline by league, season & venue",
        "The expected 1st-innings total at that specific stadium, in that specific league and year.",
        "Used identically for both innings: 1st-innings batters are judged against the ground's par; 2nd-innings players are judged against the actual target (or DLS target in rain-shortened games).",
        "170/5 at Chennai (par ~162) is an above-par batting effort, while 170/5 at Chinnaswamy or Hyderabad (par ~205) is well below par.",
        "**How small grounds are handled:** If a stadium has only hosted 3 matches this year, its par shrinks smoothly toward that league-season average (and for T20Is, by year and host country) so one freak 250-run game doesn't distort every rating.",
    )
    _metric_card(
        "Duckworth-Lewis Pro (`R(b, w, λ)`)",
        "Runs still to come from any state",
        "Estimates how many runs an average batting team will score from right now until the end of the innings, given balls remaining, wickets in hand, and how high-scoring the pitch is (`λ`).",
        "Powers **Impact** and **Win Probability**. Unlike basic DLS tables built for one scoring era, the `λ` scaling adapts to modern 200+ T20 pitches.",
        "With 36 balls left and 7 wickets in hand on a 180-par pitch, `R` might project ~68 more runs. Losing a wicket right then drops `R` by ~11–12 runs — that's the hidden cost of the wicket.",
        "You don't need to track `λ` directly — just look at the **Projected final total** and **Par at this stage** in the Dugout simulator.",
    )
    _metric_card(
        "Win Probability (`P = r^n / (1 + r^n)`)",
        "From projected runs to match odds",
        "Converts the score ratio `r` (1st innings: projected total ÷ par; 2nd innings: DL expected runs remaining ÷ runs still needed) into a win percentage using a Pythagorean power law (`n ≈ 6`).",
        "Every ball shifts win probability from `WP before` to `WP after`. The difference is **WPA**.",
        "If a chasing team needs 40 off 24 balls and DL expects 44 runs (`r = 1.10`), win probability is around `64%`. A dot ball nudges `r` down; a six pushes `r` up.",
        "Checked out-of-sample across thousands of matches (`~0.81` overall AUC, `~0.90` in 2nd-innings chases).",
    )

with tab_exp:
    st.caption("Plain-English definitions for the scouting, matchup, and explorer pages.")
    e1, e2 = st.columns(2)
    with e1:
        with st.container(border=True):
            st.markdown("**Control % & False shot %**")
            st.markdown(
                "- **Control % (batters):** Share of balls where the batter was cleanly in control — not edged, beaten, mistimed, or hit on the pad (leaves count as control).\n"
                "- **False shot % (bowlers):** The flip side (`100% − Control %`): how often the bowler forced an edge, beat the bat, or induced a mishit.\n"
                "- **Data note:** Recorded ball-by-ball in Cricket Australia feeds (T20 Blast and some T20Is); shows `–` for IPL and SMAT.\n"
                "- **Good number:** `78%+` Control is steady; `<70%` against a specific length/line signals a clear weakness to attack."
            )
        with st.container(border=True):
            st.markdown("**Non-boundary SR & Non-boundary Econ**")
            st.markdown(
                "- Removes 4s and 6s completely so you see how well a batter rotates strike (or how tightly a bowler restricts 1s and 2s) *between the ropes*.\n"
                "- **Good number (batters):** `85+` Non-boundary SR means constant singles/twos with low dot pressure. **Bowlers:** under `5.00` Non-boundary Econ shows strong dot-ball squeeze."
            )
    with e2:
        with st.container(border=True):
            st.markdown("**Gear-Shift Index & Boundary Frequency**")
            st.markdown(
                "- **Gear-Shift Index:** Strike rate after ball 15 divided by strike rate in balls 1–10.\n"
                "- **Good number:** `1.25×`+ shows a batter who accelerates sharply once set; `~1.00×` means flat pacing (or someone who attacks from ball one).\n"
                "- **Balls / boundary & Balls / six:** Lower is more explosive (`4.5–5.5` balls per boundary is elite power-hitting)."
            )
        with st.container(border=True):
            st.markdown("**Phase Fit, Matchup Edge & Safety Edge**")
            st.markdown(
                "- Used on **Plan for a batter**, **Use a bowler**, and **Who bats next**.\n"
                "- **Strike-rate edge:** Runs per 100 balls above/below par against pace or spin (shrunk toward zero on small samples).\n"
                "- **Safety edge:** How much less often the batter gets out than par (positive = safer).\n"
                "- **Control edge:** Control % above/below par on a bowler's stock lengths."
            )

st.markdown("##### Where to use these metrics")
l1, l2, l3, l4 = st.columns(4)
l1.page_link("views/player_value.py", label="Player value", icon=":material/leaderboard:")
l2.page_link("views/compare.py", label="Compare players", icon=":material/compare_arrows:")
if balls_path() is not None:
    l3.page_link("views/batter_explorer.py", label="Batter explorer", icon=":material/person_search:")
    l4.page_link("views/bowler_explorer.py", label="Bowler explorer", icon=":material/radar:")
else:
    l3.page_link("views/batter_plan.py", label="Plan for a batter", icon=":material/target:")
    l4.page_link("views/batting_order.py", label="Who bats next", icon=":material/format_list_numbered:")

footer()
