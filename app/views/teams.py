import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from lib import (
    BLUE, DIV_MID, EXPLORER_PHASES as PHASE_LBL, ORANGE, SURFACE,
    attach_bowling_team, balls, footer, header, is_local, local_match_dates,
    illegal_boundary_runs, non_boundary_econ, non_boundary_sr, norm_team_series, signed, tiles,
)

STYLES = ["Pace", "OB", "LB", "SLA", "LWS"]

header(
    "Team profiles & phases",
    "Phase identity, non-boundary control, pace vs spin vulnerabilities, and match-by-match net WPA for teams.",
    eyebrow="Local workbench · Teams",
)

if not is_local():
    st.info("This view is enabled only in the local app.")
    st.stop()

d = balls()
if d is None:
    st.info("Ball-by-ball table missing.")
    st.stop()

y0, y1 = int(d.year.min()), int(d.year.max())
c1, c2, c3, c4 = st.columns([1.4, 1.4, 1.2, 1.2])
leagues = sorted(d.league.cat.categories)
lg = c1.multiselect("League", leagues, default=["IPL"] if "IPL" in leagues else [leagues[0]])
yrs = c2.slider("Seasons", y0, y1, (max(y0, y1 - 2), y1))
min_m = c3.number_input("Min matches", 1, 100, 5, 1)
phase_pick = c4.multiselect("Phases", list(PHASE_LBL), default=list(PHASE_LBL), format_func=lambda p: p)

m = d.year.between(*yrs) & (d.league.isin(lg) if lg else True) & d.phase.isin(phase_pick or list(PHASE_LBL))
COLS = [
    "match_id", "innings", "seq", "year", "batting_team", "kind", "style", "phase",
    "team_wkt", "runs", "bat_runs", "conceded", "wide", "legal", "out", "bowler_wkt",
    "raa", "team_wpa", "b_raa",
]
sub = d.loc[m, COLS].copy()
if sub.empty:
    st.warning("No matches for these filters.")
    st.stop()

for col in ("runs", "bat_runs", "conceded", "wide", "legal"):
    sub[col] = sub[col].astype("int64")
sub = attach_bowling_team(sub)
sub["wpa"] = sub.team_wpa
sub["b_wpa"] = -sub.team_wpa
sub["batting_team"] = norm_team_series(sub["batting_team"])
sub["bowling_team"] = norm_team_series(sub["bowling_team"])

# Team batting summary
bat_nw = sub[sub.wide == 0]
bat_t = bat_nw.groupby("batting_team", observed=True).agg(
    Matches=("match_id", "nunique"),
    Balls=("bat_runs", "size"),
    Runs=("bat_runs", "sum"),
    Outs=("out", "sum"),
    Dots=("bat_runs", lambda s: int((s == 0).sum())),
    Fours=("bat_runs", lambda s: int((s == 4).sum())),
    Sixes=("bat_runs", lambda s: int((s == 6).sum())),
    Bat_RAA=("raa", "sum"),
    Bat_WPA=("wpa", "sum"),
)
bat_t = bat_t[bat_t.Matches >= min_m].copy()
team_totals = sub.groupby("batting_team", observed=True).agg(
    team_runs=("runs", "sum"), lost=("team_wkt", "sum"), valid=("legal", "sum")
)
bat_t["Outs"] = team_totals.lost
bat_t["Bat_WPA"] = sub.groupby("batting_team",observed=True).wpa.sum()
bat_t["Bat RPO"] = 6.0 * team_totals.team_runs / team_totals.valid.replace(0, np.nan)
bat_t["Bat Bnd %"] = 100.0 * (bat_t.Fours + bat_t.Sixes) / bat_t.Balls.clip(lower=1)
bat_t["Bat Dot %"] = 100.0 * bat_t.Dots / bat_t.Balls.clip(lower=1)
bat_t["Non-Bnd SR"] = non_boundary_sr(bat_t.Runs, bat_t.Balls, bat_t.Fours, bat_t.Sixes)
bat_t["Bat RAA/100"] = 100.0 * bat_t.Bat_RAA / bat_t.Balls.clip(lower=1)

# Team bowling summary
bowl_sub = sub[sub.bowling_team.notna()].copy()
lb = bowl_sub[bowl_sub.legal == 1]
lb_agg = lb.groupby("bowling_team", observed=True).agg(
    Dots=("conceded", lambda s: int((s == 0).sum())),
    Fours=("bat_runs", lambda s: int((s == 4).sum())),
    Sixes=("bat_runs", lambda s: int((s == 6).sum())),
)
nw_b = bowl_sub[bowl_sub.wide == 0].groupby("bowling_team", observed=True).agg(
    NW_balls=("legal", "size"),
    Bowl_RAA=("b_raa", "sum"),
    Bowl_WPA=("b_wpa", "sum"),
)
bowl_t = bowl_sub.groupby("bowling_team", observed=True).agg(
    Matches=("match_id", "nunique"),
    Legal=("legal", "sum"),
    Conceded=("conceded", "sum"),
    Wkts=("bowler_wkt", "sum"),
).join(lb_agg).join(nw_b)
bowl_t = bowl_t[bowl_t.Matches >= min_m].copy()
bowl_t["Bowl_WPA"] = bowl_sub.groupby("bowling_team",observed=True).b_wpa.sum()
bowl_t["Bowl Econ"] = 6.0 * bowl_t.Conceded / bowl_t.Legal.replace(0, np.nan)
bowl_t["Bowl Dot %"] = 100.0 * bowl_t.Dots / bowl_t.Legal.replace(0, np.nan)
bowl_t["Non-Bnd Econ"] = non_boundary_econ(bowl_t.Conceded, bowl_t.Legal, bowl_t.Fours, bowl_t.Sixes, illegal_boundary_runs(bowl_sub, "bowling_team").reindex(bowl_t.index))
bowl_t["Bowl RAA/100"] = 100.0 * bowl_t.Bowl_RAA / bowl_t.NW_balls.clip(lower=1)

net = bat_t[["Matches", "Bat RPO", "Bat Bnd %", "Bat Dot %", "Non-Bnd SR", "Bat RAA/100", "Bat_WPA"]].join(
    bowl_t[["Bowl Econ", "Bowl Dot %", "Non-Bnd Econ", "Bowl RAA/100", "Bowl_WPA"]],
    how="inner",
)
net["Net RAA/100"] = net["Bat RAA/100"] + net["Bowl RAA/100"]
games = pd.concat([sub[["match_id","batting_team"]],bowl_sub[["match_id","bowling_team"]].rename(columns={"bowling_team":"batting_team"})])
net["Matches"] = games.groupby("batting_team",observed=True).match_id.nunique()
# Only complete, comparable pairs of innings belong in the denominator.
paired = sub.groupby("match_id",observed=True).agg(innings=("innings","nunique"),valid=("team_wpa","count"),events=("seq","size"))
good = paired.index[(paired.innings==2)&(paired.valid==paired.events)]
bat_wp = sub[sub.match_id.isin(good)].groupby(["batting_team","match_id"],observed=True).team_wpa.sum()
bowl_wp = bowl_sub[bowl_sub.match_id.isin(good)].groupby(["bowling_team","match_id"],observed=True).team_wpa.sum()
bowl_wp.index.names = bat_wp.index.names
net["Net WPA/match"] = (bat_wp-bowl_wp).groupby(level=0,observed=True).mean()
st.caption("Team WPA includes wides and fielding events, in probability units. Net WPA uses matches with both innings and valid probabilities. A value of +0.10 means a gain of 10 percentage points.")
net = net.sort_values("Net RAA/100", ascending=False).reset_index().rename(columns={"index": "Team", "batting_team": "Team"})
if "Team" not in net.columns:
    net = net.rename(columns={net.columns[0]: "Team"})

tab_rank, tab_deep = st.tabs(["League team rankings", "Team deep dive"])

with tab_rank:
    N = st.column_config.NumberColumn
    show = ["Team", "Matches", "Bat RPO", "Non-Bnd SR", "Bat Bnd %", "Bat Dot %", "Bat RAA/100",
            "Bowl Econ", "Non-Bnd Econ", "Bowl Dot %", "Bowl RAA/100", "Net RAA/100", "Net WPA/match"]
    st.dataframe(
        net[show], hide_index=True, width="stretch", height=420,
        column_config={
            "Bat RPO": N(format="%.2f"), "Non-Bnd SR": N(format="%.1f"),
            "Bat Bnd %": N(format="%.1f"), "Bat Dot %": N(format="%.1f"),
            "Bat RAA/100": N(format="%+.1f"), "Bowl Econ": N(format="%.2f"),
            "Non-Bnd Econ": N(format="%.2f"), "Bowl Dot %": N(format="%.1f"),
            "Bowl RAA/100": N(format="%+.1f"), "Net RAA/100": N(format="%+.1f"),
            "Net WPA/match": N(format="%+.3f"),
        },
    )
    if len(net):
        st.markdown("**Team balance: Batting RAA/100 vs Bowling RAA saved/100**")
        base = alt.Chart(net).encode(
            x=alt.X("Bat RAA/100:Q", title="Batting RAA per 100 balls"),
            y=alt.Y("Bowl RAA/100:Q", title="Bowling RAA saved per 100 balls"),
        )
        pts = base.mark_circle(size=120, color=BLUE, opacity=0.85).encode(
            tooltip=["Team", "Matches", alt.Tooltip("Bat RAA/100:Q", format="+.1f"), alt.Tooltip("Bowl RAA/100:Q", format="+.1f"), alt.Tooltip("Net RAA/100:Q", format="+.1f")]
        )
        lbl = base.mark_text(dy=-11, fontSize=11, color="#c3c2b7").encode(text="Team:N")
        st.altair_chart((pts + lbl).properties(height=360).interactive(), width="stretch")

with tab_deep:
    team_list = net["Team"].tolist() if len(net) else sorted(bat_t.index.tolist())
    if not team_list:
        st.info("No teams meet the minimum match filter.")
        st.stop()
    team = st.selectbox("Select team", team_list)
    row = net[net.Team == team].iloc[0] if len(net[net.Team == team]) else None
    if row is not None:
        tiles([
            ("Matches", f"{int(row.Matches)}", f"{yrs[0]}–{yrs[1]}", None, None),
            ("Bat RAA/100", f"{row['Bat RAA/100']:+.1f}", f"RPO {row['Bat RPO']:.2f} · NB SR {row['Non-Bnd SR']:.1f}", signed(row["Bat RAA/100"]), None),
            ("Bowl RAA/100", f"{row['Bowl RAA/100']:+.1f}", f"Econ {row['Bowl Econ']:.2f} · NB Econ {row['Non-Bnd Econ']:.2f}", signed(row["Bowl RAA/100"]), None),
            ("Net RAA/100", f"{row['Net RAA/100']:+.1f}", f"Net WPA/match {row['Net WPA/match']:+.3f}", signed(row["Net RAA/100"]), None),
        ], min_w=170)

    # Phase identity
    tb = bat_nw[bat_nw.batting_team == team]
    tw = bowl_sub[(bowl_sub.bowling_team == team) & (bowl_sub.wide == 0)]
    ph_b = tb.groupby("phase", observed=True).agg(b=("bat_runs", "size"), raa=("raa", "sum")).assign(
        r100=lambda x: 100.0 * x.raa / x.b, Side="Batting"
    )
    ph_w = tw.groupby("phase", observed=True).agg(b=("legal", "size"), raa=("b_raa", "sum")).assign(
        r100=lambda x: 100.0 * x.raa / x.b, Side="Bowling"
    )
    ph_all = pd.concat([ph_b, ph_w]).reset_index()
    ph_all["Phase"] = ph_all.phase.map(PHASE_LBL)

    a, b = st.columns(2)
    with a:
        st.markdown("**Phase RAA per 100 balls: Batting vs Bowling**")
        st.altair_chart(
            alt.Chart(ph_all).mark_bar(cornerRadiusEnd=4).encode(
                x=alt.X("Phase:N", sort=[PHASE_LBL[p] for p in PHASE_LBL], title=None, axis=alt.Axis(labelAngle=0)),
                xOffset="Side:N",
                y=alt.Y("r100:Q", title="RAA / RAA saved per 100 balls"),
                color=alt.Color("Side:N", scale=alt.Scale(domain=["Batting", "Bowling"], range=[BLUE, ORANGE]), legend=alt.Legend(orient="top"), title=None),
                tooltip=["Phase", "Side", "b", alt.Tooltip("r100:Q", format="+.1f")],
            ).properties(height=320),
            width="stretch",
        )
    with b:
        st.markdown("**Batting vs Bowling Styles (RAA per 100 balls)**")
        st_b = tb.groupby("style", observed=True).agg(Balls=("bat_runs", "size"), RAA=("raa", "sum"))
        st_b["Bat RAA/100"] = 100.0 * st_b.RAA / st_b.Balls.clip(lower=1)
        st_w = tw.groupby("style", observed=True).agg(Balls=("legal", "size"), RAA=("b_raa", "sum"))
        st_w["Bowl RAA/100"] = 100.0 * st_w.RAA / st_w.Balls.clip(lower=1)
        st_m = pd.DataFrame({"Style": STYLES}).set_index("Style")
        st_m["Bat Balls"] = st_b["Balls"]
        st_m["Bat RAA/100"] = st_b["Bat RAA/100"]
        st_m["Bowl Balls"] = st_w["Balls"]
        st_m["Bowl RAA/100"] = st_w["Bowl RAA/100"]
        N = st.column_config.NumberColumn
        st.dataframe(
            st_m.reset_index(), hide_index=True, width="stretch",
            column_config={"Bat RAA/100": N(format="%+.1f"), "Bowl RAA/100": N(format="%+.1f")},
        )

    # Recent match trajectory
    dates = local_match_dates()
    mb_m = sub[sub.batting_team==team].groupby("match_id", observed=True).agg(Opp=("bowling_team", "first"), Bat_RAA=("raa", "sum"), Bat_WPA=("wpa", "sum"))
    mw_m = bowl_sub[bowl_sub.bowling_team==team].groupby("match_id", observed=True).agg(Opp=("batting_team", "first"), Bowl_RAA=("b_raa", "sum"), Bowl_WPA=("b_wpa", "sum"))
    mm = mb_m.join(mw_m, suffixes=("_b", "_w"), how="outer").reset_index()
    mm["Opponent"] = mm["Opp_b"].fillna(mm["Opp_w"])
    mm["Date"] = mm["match_id"].map(dates).fillna("")
    mm["Net RAA"] = mm["Bat_RAA"].fillna(0) + mm["Bowl_RAA"].fillna(0)
    mm["Net WPA"] = (mm["Bat_WPA"] + mm["Bowl_WPA"]).where(mm.match_id.isin(good))
    mm = mm.sort_values(["Date", "match_id"], ascending=[False, False]).head(15)
    st.markdown("**Recent matches (latest 15)**")
    N = st.column_config.NumberColumn
    st.dataframe(
        mm[["Date", "Opponent", "Bat_RAA", "Bowl_RAA", "Net RAA", "Net WPA"]],
        hide_index=True, width="stretch",
        column_config={
            "Bat_RAA": N("Bat RAA", format="%+.1f"), "Bowl_RAA": N("Bowl RAA", format="%+.1f"),
            "Net RAA": N(format="%+.1f"), "Net WPA": N(format="%+.3f"),
        },
    )

footer()
