import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from lib import (
    BLUE, EXPLORER_PHASES as PHASE_LBL, LENGTHS, LINES, ORANGE, PACE_SPIN, VENUE_ALIASES,
    balls, footer, header, norm_venue_series, pillar_csv, pitch_map, section_head, signed, tiles,
)

header(
    "Venue and conditions",
    "Ground par, pace vs spin split, length effectiveness, and innings trends for match prep.",
    eyebrow="Match day",
)

d = balls()
if d is None:
    st.info("This page needs the ball-by-ball table. Build it with `python metrics/ball_tags.py`, then reload.")
    st.stop()

# Pre-compute canonical venue counts using minimal columns to keep memory low
v_pairs = d.loc[d.venue.notna(), ["venue", "match_id"]].drop_duplicates()
v_pairs["venue_n"] = norm_venue_series(v_pairs["venue"])
v_counts = v_pairs.groupby("venue_n")["match_id"].nunique()
venues = v_counts[v_counts >= 5].sort_values(ascending=False).index.tolist()
if not venues:
    venues = sorted(v_pairs["venue_n"].dropna().unique().tolist())

default_venue = next((v for v in venues if "Wankhede" in v), venues[0])
y0, y1 = int(d.year.min()), int(d.year.max())

c1, c2, c3 = st.columns([2.2, 1.3, 1.5])
venue = c1.selectbox("Venue (5+ matches)", venues, index=venues.index(default_venue))
lg = c2.multiselect("League", sorted(d.league.cat.categories), placeholder="All leagues")
yrs = c3.slider("Seasons", y0, y1, (max(y0, y1 - 4), y1))

venue_variants = [venue] + [k for k, val in VENUE_ALIASES.items() if val == venue]
m_base = d.year.between(*yrs) & (d.league.isin(lg) if lg else True)
m_ven = m_base & d.venue.isin(venue_variants)

COLS = [
    "match_id", "innings", "year", "batter", "bowler", "kind", "phase",
    "length", "line", "bat_runs", "conceded", "wide", "legal", "out",
    "bowler_wkt", "raa", "b_raa", "balls_before",
]
v = d.loc[m_ven, COLS].copy()
if v.empty:
    st.warning(f"No matches at {venue} for the selected filters.")
    st.stop()
for c in ("bat_runs", "conceded", "wide", "legal"):
    v[c] = v[c].astype("int64")

n_matches = int(v.match_id.nunique())

# Completed 1st-innings totals (innings==1 with 120 legal balls or 10 wickets)
v_runs = d.loc[m_ven, ["match_id", "innings", "runs", "legal", "team_wkt"]].copy()
for c in ("runs", "legal"):
    v_runs[c] = v_runs[c].astype("int64")
inn_tot = v_runs.groupby(["match_id", "innings"], observed=True).agg(
    total=("runs", "sum"), legal=("legal", "sum"), wkts=("team_wkt", "sum")
).reset_index()
full_i1 = inn_tot[(inn_tot.innings == 1) & ((inn_tot.legal == 120) | (inn_tot.wkts >= 10))]
avg_i1 = full_i1.total.mean() if len(full_i1) else np.nan

# Pace vs Spin & 1st vs 2nd innings RPO
i1 = v[v.innings == 1]
i2 = v[v.innings == 2]
rpo1 = 6 * v_runs[v_runs.innings == 1].runs.sum() / max(int(i1.legal.sum()), 1)
rpo2 = 6 * v_runs[v_runs.innings == 2].runs.sum() / max(int(i2.legal.sum()), 1)

pace = v[v.kind == "pace"]
spin = v[v.kind == "spin"]
pace_econ = 6 * pace.conceded.sum() / max(int(pace.legal.sum()), 1)
spin_econ = 6 * spin.conceded.sum() / max(int(spin.legal.sum()), 1)
pace_b_wkt = pace.legal.sum() / pace.bowler_wkt.sum() if pace.bowler_wkt.sum() else np.nan
spin_b_wkt = spin.legal.sum() / spin.bowler_wkt.sum() if spin.bowler_wkt.sum() else np.nan
bnd_pct = 100 * v[v.legal == 1].bat_runs.isin([4, 6]).mean() if (v.legal == 1).any() else np.nan

tiles(
    [
        ("Matches", f"{n_matches:,}", f"{yrs[0]}–{yrs[1]}", None, None),
        ("Avg 1st inns total", f"{avg_i1:.0f}" if pd.notna(avg_i1) else "–", f"{len(full_i1)} 120-ball or all-out inns", None, None),
        ("1st vs 2nd inns RPO", f"{rpo1:.2f} / {rpo2:.2f}", "batting 1st vs chasing", None, None),
        ("Pace economy", f"{pace_econ:.2f}", f"{pace_b_wkt:.1f} balls/wkt", None, None),
        ("Spin economy", f"{spin_econ:.2f}", f"{spin_b_wkt:.1f} balls/wkt", None, None),
        ("Boundary %", f"{bnd_pct:.1f}%" if pd.notna(bnd_pct) else "–", "of legal balls", None, None),
    ],
    min_w=150,
)

# Baseline across all venues for comparison (minimal column slice)
base_df = d.loc[m_base, ["phase", "kind", "conceded", "legal", "bowler_wkt"]].copy()
base_df["conceded"] = base_df["conceded"].astype("int64")
base_df["legal"] = base_df["legal"].astype("int64")
base_pk = base_df.groupby(["phase", "kind"], observed=True).agg(
    runs=("conceded", "sum"), legal=("legal", "sum"), wkts=("bowler_wkt", "sum")
).reset_index()
base_pk["base_econ"] = 6 * base_pk.runs / base_pk.legal.replace(0, np.nan)
base_pk["base_wkt_100"] = 100 * base_pk.wkts / base_pk.legal.replace(0, np.nan)

ven_pk = v.groupby(["phase", "kind"], observed=True).agg(
    runs=("conceded", "sum"), legal=("legal", "sum"), wkts=("bowler_wkt", "sum")
).reset_index()
ven_pk["econ"] = 6 * ven_pk.runs / ven_pk.legal.replace(0, np.nan)
ven_pk["wkt_100"] = 100 * ven_pk.wkts / ven_pk.legal.replace(0, np.nan)
pk = ven_pk.merge(base_pk[["phase", "kind", "base_econ", "base_wkt_100"]], on=["phase", "kind"], how="left")
pk["Phase"] = pk.phase.map(PHASE_LBL)
pk["Econ vs avg"] = pk.econ - pk.base_econ

tab_ph, tab_zone, tab_top = st.tabs(["Phase & pace/spin", "Length & line map", "Top performers here"])

with tab_ph:
    a, b = st.columns(2)
    phase_order = [PHASE_LBL[p] for p in PHASE_LBL]
    with a:
        st.markdown("**Economy by phase: Pace vs Spin**")
        ch = alt.Chart(pk).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("Phase:N", sort=phase_order, title=None, axis=alt.Axis(labelAngle=0)),
            xOffset="kind:N",
            y=alt.Y("econ:Q", title="Runs per over"),
            color=alt.Color("kind:N", scale=alt.Scale(**PACE_SPIN), title=None, legend=alt.Legend(orient="top")),
            tooltip=[
                "Phase", "kind",
                alt.Tooltip("econ:Q", format=".2f", title="Venue econ"),
                alt.Tooltip("base_econ:Q", format=".2f", title="All venues econ"),
                alt.Tooltip("Econ vs avg:Q", format="+.2f"),
                "legal", "wkts",
            ],
        ).properties(height=340)
        st.altair_chart(ch, width="stretch")
    with b:
        st.markdown("**Wickets per 100 balls by phase**")
        ch2 = alt.Chart(pk).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("Phase:N", sort=phase_order, title=None, axis=alt.Axis(labelAngle=0)),
            xOffset="kind:N",
            y=alt.Y("wkt_100:Q", title="Wickets per 100 legal balls"),
            color=alt.Color("kind:N", scale=alt.Scale(**PACE_SPIN), title=None, legend=alt.Legend(orient="top")),
            tooltip=[
                "Phase", "kind",
                alt.Tooltip("wkt_100:Q", format=".2f", title="Venue wkts/100b"),
                alt.Tooltip("base_wkt_100:Q", format=".2f", title="All venues wkts/100b"),
                "wkts", "legal",
            ],
        ).properties(height=340)
        st.altair_chart(ch2, width="stretch")

    st.markdown("**Season scoring trend at this venue**")
    yr_trend = (
        d.loc[m_ven, ["year", "runs", "legal", "bowler_wkt"]]
        .groupby("year", as_index=False)
        .agg(runs=("runs", "sum"), legal=("legal", "sum"), wkts=("bowler_wkt", "sum"))
    )
    yr_trend["RPO"] = 6 * yr_trend.runs / yr_trend.legal.replace(0, np.nan)
    st.altair_chart(
        alt.Chart(yr_trend).mark_line(point=True, color=BLUE, strokeWidth=2.5).encode(
            x=alt.X("year:O", title="Season"),
            y=alt.Y("RPO:Q", title="Runs per over", scale=alt.Scale(zero=False)),
            tooltip=["year", alt.Tooltip("RPO:Q", format=".2f"), "legal", "wkts"],
        ).properties(height=240),
        width="stretch",
    )

    st_splits = pillar_csv("p2", "venue_start_time_splits.csv")
    v_st = st_splits[st_splits["venue"] == venue]
    section_head("Afternoon (Day) vs. Evening (Night / Dew) Start-Time Split", "IPL 2020–2026 matches split by match start time (IST <17:30 vs ≥17:30)")
    N_st = st.column_config.NumberColumn
    st_cfg = {
        "venue": "Venue", "start_slot": "Start Slot", "matches": N_st("Matches", format="%d"),
        "avg_1st_total": N_st("Avg 1st Total", format="%.1f"),
        "rpo_1st": N_st("1st Inns RPO", format="%.2f"), "rpo_2nd": N_st("2nd Inns RPO", format="%.2f"),
        "dew_shift_rpo": N_st("Dew Shift (2nd−1st)", format="%+.2f"),
        "chase_win_pct": N_st("Chase Win %", format="%.1f%%"),
        "pace_econ": N_st("Pace Econ", format="%.2f"), "spin_econ": N_st("Spin Econ", format="%.2f"),
        "spin_econ_adv": N_st("Spin Econ Adv", format="%+.2f"),
    }
    if not v_st.empty:
        st.dataframe(v_st, hide_index=True, width="stretch", column_config=st_cfg)
    else:
        st.caption(f"No IPL 2020–26 start-time split (min 3 matches/slot) for {venue}. Showing all qualifying IPL venues:")
        st.dataframe(st_splits, hide_index=True, width="stretch", column_config=st_cfg)

    fu_splits = pillar_csv("p2", "venue_fresh_vs_used_splits.csv")
    v_fu = fu_splits[fu_splits["venue"] == venue]
    section_head("Fresh (Early Season) vs. Used (Late Season) Surface Lifecycle", "Compares Games 1–3 at a venue in a season (fresh strips) vs Games 4+ (worn late-season surfaces) across IPL 2020–2026")
    fu_cfg = {**st_cfg, "surface_stage": "Surface Stage"}
    if not v_fu.empty:
        st.dataframe(v_fu, hide_index=True, width="stretch", column_config=fu_cfg)
    else:
        st.caption(f"No IPL 2020–26 Fresh vs Used split (min 4 matches/stage) for {venue}. Showing all qualifying IPL venues:")
        st.dataframe(fu_splits, hide_index=True, width="stretch", column_config=fu_cfg)

with tab_zone:
    k_pick = st.radio("Bowler kind", ["pace", "spin"], horizontal=True, format_func=str.title)
    vz = v[(v.kind == k_pick) & v.length.notna() & v.line.notna()]
    if len(vz) < 30:
        st.info("Not enough commentary length/line tags for this bowler type at this venue.")
    else:
        metric = st.radio("Colour pitch map by", ["Economy", "Wicket %", "RAA saved per ball"], horizontal=True)
        g = vz.groupby(["length", "line"], observed=True).agg(
            balls=("conceded", "size"),
            runs=("conceded", "sum"),
            legal=("legal", "sum"),
            wkts=("bowler_wkt", "sum"),
            raa=("b_raa", "mean"),
        ).reset_index()
        g = g[g.balls >= 8]
        g["Economy"] = 6 * g.runs / g.legal.replace(0, np.nan)
        g["Wicket %"] = 100 * g.wkts / g.legal.replace(0, np.nan)
        g["RAA saved per ball"] = g.raa
        if g.empty:
            st.info("Cells have fewer than 8 balls under these filters.")
        else:
            c_map, c_tbl = st.columns([1.25, 1])
            with c_map:
                mid = {
                    "Economy": float(6 * vz.conceded.sum() / max(vz.legal.sum(), 1)),
                    "Wicket %": float(100 * vz.bowler_wkt.sum() / max(vz.legal.sum(), 1)),
                    "RAA saved per ball": 0.0,
                }[metric]
                pitch_map(
                    g.drop(columns=["runs", "legal", "raa"]),
                    metric,
                    ".2f" if metric != "Wicket %" else ".1f",
                    mid,
                    good_high=(metric == "Economy"),
                )
            with c_tbl:
                st.markdown(f"**By length ({k_pick})**")
                lt = v[(v.kind == k_pick) & v.length.notna()].groupby("length", observed=True).agg(
                    Balls=("conceded", "size"),
                    runs=("conceded", "sum"),
                    legal=("legal", "sum"),
                    Wkts=("bowler_wkt", "sum"),
                    RAA_saved=("b_raa", "mean"),
                ).reindex(LENGTHS).dropna(subset=["Balls"])
                lt["Share %"] = 100 * lt.Balls / lt.Balls.sum()
                lt["Economy"] = 6 * lt.runs / lt.legal.replace(0, np.nan)
                lt["Wkt %"] = 100 * lt.Wkts / lt.legal.replace(0, np.nan)
                N = st.column_config.NumberColumn
                st.dataframe(
                    lt[["Share %", "Economy", "Wkt %", "RAA_saved", "Balls"]],
                    width="stretch",
                    column_config={
                        "Share %": N(format="%.1f"),
                        "Economy": N(format="%.2f"),
                        "Wkt %": N(format="%.1f"),
                        "RAA_saved": N("RAA saved/b", format="%+.3f"),
                        "Balls": N(format="%d"),
                    },
                )

with tab_top:
    min_b = st.slider("Min balls at venue", 25, 150, 40, 5)
    a, b = st.columns(2)
    with a:
        st.markdown("**Top batters at this venue**")
        vb = v[v.wide == 0].groupby("batter", observed=True).agg(
            Balls=("bat_runs", "size"),
            Runs=("bat_runs", "sum"),
            Outs=("out", "sum"),
            RAA=("raa", "sum"),
        )
        vb = vb[vb.Balls >= min_b].copy()
        vb["SR"] = 100 * vb.Runs / vb.Balls
        vb["RAA/100"] = 100 * vb.RAA / vb.Balls
        N = st.column_config.NumberColumn
        st.dataframe(
            vb.sort_values("RAA/100", ascending=False).head(15)[["Balls", "Runs", "Outs", "SR", "RAA", "RAA/100"]],
            width="stretch",
            column_config={"SR": N(format="%.1f"), "RAA": N(format="%+.1f"), "RAA/100": N(format="%+.1f")},
        )
    with b:
        st.markdown("**Top bowlers at this venue**")
        vw = v.groupby("bowler", observed=True).agg(
            Nonwide=("wide", lambda s: int(s.eq(0).sum())),
            Balls=("legal", "sum"),
            Runs=("conceded", "sum"),
            Wkts=("bowler_wkt", "sum"),
            RAA=("b_raa", "sum"),
        )
        vw = vw[vw.Balls >= min_b].copy()
        vw["Econ"] = 6 * vw.Runs / vw.Balls.replace(0, np.nan)
        vw["RAA/100"] = 100 * vw.RAA / vw.Nonwide.replace(0, np.nan)
        st.dataframe(
            vw.sort_values("RAA/100", ascending=False).head(15)[["Balls", "Runs", "Wkts", "Econ", "RAA", "RAA/100"]],
            width="stretch",
            column_config={"Econ": N(format="%.2f"), "RAA": N(format="%+.1f"), "RAA/100": N(format="%+.1f")},
        )

footer()
