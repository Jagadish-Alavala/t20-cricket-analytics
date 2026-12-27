import altair as alt
import streamlit as st
from lib import data, footer, header

header("Player value", "Situation-adjusted value for every player and season, in available competitions. Use it for "
       "retention, the auction and squad building.", eyebrow="Squad and auction")
METRIC_NAMES = {
    "wpa": "WPA (probability change)",
    "raa": "RAA (runs above average)",
    "impact": "Impact (runs + wicket value)",
    "adj_impact_100": "Adj. Impact / 100 (vs opponents)",
    "impact_100": "Impact / 100",
    "wpa_100": "WPA / 100",
    "raa_100": "RAA / 100",
    "waa": "WAA (wickets above average)",
    "avg_leverage": "Avg Leverage (pressure)",
}


def seasons(col, start, end, key):
    if start == end:
        col.caption(f"Only season available · {start}")
        return start, end
    return col.slider("Seasons", start, end, (max(start, end - 3), end), key=key)


with st.expander("What the metrics mean (plain-English guide & benchmarks)", expanded=False):
    st.write("RAA compares off-bat runs or runs saved with a pooled expectation. WAA measures wickets kept or credited above expectation. Positive values favour the player.")
    st.write("Impact is the change in projected score, including the cost of the ball and wickets. Adjusted Impact accounts for opponent strength. Leverage compares a six and a wicket on the next legal delivery.")
    st.write("WPA is the sum of estimated probability changes. A value of +0.10 means ten percentage points. WPA/100 uses the valid WP balls column. Player model totals exclude wides.")
    st.page_link("views/glossary.py",label="Open the live percentile benchmarks")

tab_bat, tab_bowl, tab_ar = st.tabs(["Batting", "Bowling", "All-rounders (combined)"])
for tab, file, runs_label in ((tab_bat, "batting_seasons.csv", "runs"), (tab_bowl, "bowling_seasons.csv", "runs conceded")):
    with tab:
        df = data(file)
        k = file[:4]
        c = st.columns([1.2, 2, 1, 1.2, 1.5])
        leagues = sorted(df.league.unique())
        lg = c[0].selectbox("League", leagues, index=leagues.index("IPL"), key=f"lg{k}")
        d = df[df.league == lg]
        y0, y1 = int(d.year.min()), int(d.year.max())
        yr = seasons(c[1], y0, y1, key=f"yr{k}")
        mb = c[2].number_input("Min balls faced" if tab is tab_bat else "Min legal balls", 30, 600, 120 if lg == "IPL" else 60, 30, key=f"mb{k}")
        sort = c[3].selectbox("Rank by", list(METRIC_NAMES), format_func=METRIC_NAMES.get, index=list(METRIC_NAMES).index("impact_100") if tab is tab_bowl else 0, key=f"s{k}")
        q = c[4].text_input("Search player", key=f"q{k}")
        if tab is tab_bowl:
            st.caption("Start with Impact / 100. In both 2025 and 2026, raw bowling Impact ranked returning players’ future Impact better than opponent-adjusted Impact. Both rates use non-wide attempts.")
        workload = d.balls if tab is tab_bat else d.legal_balls
        d = d[d.year.between(*yr) & (workload >= mb)]
        if q:
            d = d[d.player.str.contains(q, case=False, regex=False, na=False)]
        d = d.sort_values(sort, ascending=False).reset_index(drop=True)
        d.index += 1
        hi = max(float(d.wpa.abs().max()), 0.01) if len(d) else 1.0
        N = st.column_config.NumberColumn
        st.dataframe(d.drop(columns=["league", "player_key"]), width="stretch", height=440, column_config={
            "player": st.column_config.TextColumn("Player", width="medium"), "year": N("Season", format="%d"),
            "inns": N("Inns"), "balls": N("Balls faced" if tab is tab_bat else "Non-wide attempts"), "runs": N(runs_label.capitalize()),
            "sr": N("SR", format="%.1f", help="Runs per 100 balls faced"),
            "econ": N("Econ", format="%.2f", help="Runs conceded per 6 legal balls, including wides and no-ball charges. Byes and leg byes are excluded."),
            "outs": N("Outs"), "wkts": N("Wkts"),
            "impact": N("Impact", format="%+.1f", help="Runs scored/saved plus the projected-score value of wickets lost or taken"),
            "impact_100": N("Impact/100", format="%+.1f", help="Impact per 100 balls — puts different workloads on the same scale"),
            "adj_impact_100": N("Adj. Impact/100", format="%+.1f", help="Opponent-adjusted Impact per 100 balls (accounts for quality of bowlers/batters faced)"),
            "raa": N("RAA", format="%+.1f", help="Runs above average (bat) or runs saved below average (bowl) in the same match states"),
            "waa": N("WAA", format="%+.2f", help="Wickets kept (bat) or taken (bowl) compared with an average player in the same states"),
            "raa_100": N("RAA/100", format="%+.1f", help="RAA per 100 balls (+10 is strong, +20+ is elite)"),
            "wpa": st.column_config.ProgressColumn("WPA", format="%+.2f", min_value=-hi, max_value=hi,
                                                   help="Win probability added (sum of probability changes)"),
            "wp_balls": N("Valid WP balls"), "wpa_100": N("WPA/100", format="%+.2f", help="Win probability added per 100 non-wide attempts with valid probabilities"),
            "avg_leverage": N("Avg Lev", format="%.3f", help="Average match pressure per ball (win-prob swing between a six and a wicket; ~0.115 is typical)")})
        st.caption(f"{len(d)} player-seasons")
        if len(d):
            st.markdown("**Efficiency against volume**: RAA per 100 balls against total WPA. Top right is the elite "
                        "group; the plot covers the first 300 ranked rows and labels the top eight by WPA in that sample.")
            pts = d.head(300).assign(label=lambda x: x.player + " " + x.year.astype(str).str[-2:])
            base = alt.Chart(pts).encode(x=alt.X("raa_100:Q", title="RAA per 100 balls"), y=alt.Y("wpa:Q", title="WPA"))
            dots = base.mark_circle(opacity=.8, stroke="#121211", strokeWidth=1).encode(
                size=alt.Size("balls:Q", legend=None, scale=alt.Scale(range=[30, 260])),
                color=alt.Color("year:O", title="Season", scale=alt.Scale(range=["#1c5cab", "#9ec5f4"])),
                tooltip=["player", "year", "balls", "runs", alt.Tooltip("raa:Q", format="+.1f"),
                         alt.Tooltip("raa_100:Q", format="+.1f"), alt.Tooltip("wpa:Q", format="+.2f")])
            names = base.transform_filter(alt.datum.wpa >= float(pts.wpa.nlargest(8).min())).mark_text(
                align="left", dx=8, fontSize=11, color="#c3c2b7").encode(text="label:N")
            st.altair_chart((dots + names).properties(height=420).interactive(), width="stretch")

with tab_ar:
    bat_df = data("batting_seasons.csv")
    bowl_df = data("bowling_seasons.csv")
    ar = bat_df.merge(
        bowl_df.drop(columns="player"),
        on=["league", "year", "player_key"], validate="one_to_one",
        suffixes=("_bat", "_bowl"),
    )
    c = st.columns([1.2, 2, 1, 1, 1.4])
    leagues_ar = sorted(ar.league.unique())
    lg_ar = c[0].selectbox("League", leagues_ar, index=leagues_ar.index("IPL"), key="lg_ar")
    d_ar = ar[ar.league == lg_ar]
    y0, y1 = int(d_ar.year.min()), int(d_ar.year.max())
    yr_ar = seasons(c[1], y0, y1, key="yr_ar")
    mb_bat = c[2].number_input("Min bat balls", 30, 300, 60 if lg_ar == "IPL" else 30, 15, key="mb_ar_bat")
    mb_bowl = c[3].number_input("Min non-wide attempts", 30, 300, 60 if lg_ar == "IPL" else 30, 15, key="mb_ar_bowl")
    q_ar = c[4].text_input("Search player", key="q_ar")

    d_ar = d_ar[d_ar.year.between(*yr_ar) & (d_ar.balls_bat >= mb_bat) & (d_ar.balls_bowl >= mb_bowl)].copy()
    if q_ar:
        d_ar = d_ar[d_ar.player.str.contains(q_ar, case=False, regex=False, na=False)]

    d_ar["total_wpa"] = (d_ar.wpa_bat + d_ar.wpa_bowl).round(2)
    d_ar["total_raa"] = (d_ar.raa_bat + d_ar.raa_bowl).round(1)
    d_ar["total_impact"] = (d_ar.impact_bat + d_ar.impact_bowl).round(1)
    d_ar = d_ar.sort_values("total_wpa", ascending=False).reset_index(drop=True)
    d_ar.index += 1

    show_cols = [
        "player", "year", "balls_bat", "runs_bat", "sr", "balls_bowl", "wkts", "econ",
        "raa_bat", "raa_bowl", "total_raa", "wpa_bat", "wpa_bowl", "total_wpa", "total_impact",
    ]
    hi_ar = max(float(d_ar.total_wpa.abs().max()), 0.01) if len(d_ar) else 1.0
    N = st.column_config.NumberColumn
    st.dataframe(
        d_ar[show_cols],
        width="stretch",
        height=430,
        column_config={
            "player": st.column_config.TextColumn("Player", width="medium"),
            "year": N("Season", format="%d"),
            "balls_bat": N("Bat balls"), "runs_bat": N("Runs"), "sr": N("SR", format="%.1f"),
            "balls_bowl": N("Non-wide attempts"), "wkts": N("Wkts"), "econ": N("Econ", format="%.2f"),
            "raa_bat": N("Bat RAA", format="%+.1f", help="Batting runs added above average"),
            "raa_bowl": N("Bowl RAA", format="%+.1f", help="Bowling runs saved against average"),
            "total_raa": N("Total RAA", format="%+.1f", help="Combined batting + bowling runs above average"),
            "wpa_bat": N("Bat WPA", format="%+.2f", help="WPA with the bat"),
            "wpa_bowl": N("Bowl WPA", format="%+.2f", help="WPA with the ball"),
            "total_wpa": st.column_config.ProgressColumn("Total WPA", format="%+.2f", min_value=-hi_ar, max_value=hi_ar,
                                                         help="Combined WPA across batting and bowling"),
            "total_impact": N("Total Impact", format="%+.1f", help="Combined batting + bowling Impact"),
        },
    )
    st.caption(f"{len(d_ar)} all-rounder seasons")
    if len(d_ar):
        st.markdown("**Dual threat**: Batting WPA vs Bowling WPA (top right adds value with both bat and ball).")
        pts = d_ar.head(250).assign(label=lambda x: x.player + " " + x.year.astype(str).str[-2:])
        base = alt.Chart(pts).encode(x=alt.X("wpa_bat:Q", title="Batting WPA"), y=alt.Y("wpa_bowl:Q", title="Bowling WPA"))
        dots = base.mark_circle(opacity=0.8, stroke="#121211", strokeWidth=1).encode(
            size=alt.Size("total_wpa:Q", legend=None, scale=alt.Scale(range=[40, 260])),
            color=alt.Color("year:O", title="Season", scale=alt.Scale(range=["#1c5cab", "#9ec5f4"])),
            tooltip=["player", "year", alt.Tooltip("wpa_bat:Q", format="%+.2f"), alt.Tooltip("wpa_bowl:Q", format="%+.2f"),
                     alt.Tooltip("total_wpa:Q", format="%+.2f")],
        )
        names = base.transform_filter(alt.datum.total_wpa >= float(pts.total_wpa.nlargest(8).min())).mark_text(
            align="left", dx=8, fontSize=11, color="#c3c2b7"
        ).encode(text="label:N")
        st.altair_chart((dots + names).properties(height=400).interactive(), width="stretch")
footer()
