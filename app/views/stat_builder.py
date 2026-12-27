import numpy as np
import pandas as pd
import streamlit as st
from lib import (
    EXPLORER_PHASES as PHASE_LBL, LENGTHS, LINES, VARIATIONS,
    dismissal_events, attach_bowling_team, balls, footer, header,
    illegal_boundary_runs, non_boundary_econ, non_boundary_sr,
)

STYLES = ["Pace", "OB", "LB", "SLA", "LWS"]

header(
    "Stat builder",
    "Slice and group deliveries by any combination of phase, bowler style, length, line, innings, hand, and league.",
    eyebrow="Explorers · Custom queries",
)

d = balls()
if d is None:
    st.info("Ball-by-ball table missing.")
    st.stop()

y0, y1 = int(d.year.min()), int(d.year.max())

side = st.sidebar.radio("Discipline", ["Batting", "Bowling"], horizontal=True)
with st.sidebar.form("sb_form"):
    grp_opts = {
        "Player": "batter" if side == "Batting" else "bowler",
        "Team": "batting_team" if side == "Batting" else "bowling_team",
        "Season": "year",
        "League": "league",
        "Venue": "venue",
        "Phase": "phase",
        "Bowler style": "style",
        "Length": "length",
        "Line": "line",
        "Variation": "variation",
        "Shot" if side == "Batting" else "Batter hand": "shot" if side == "Batting" else "bat_hand",
    }
    group_label = st.selectbox("Group by", list(grp_opts))
    lg = st.multiselect("League", sorted(d.league.cat.categories), placeholder="All leagues")
    yrs = st.slider("Seasons", y0, y1, (max(y0, y1 - 2), y1))
    inns = st.pills("Innings", [1, 2], selection_mode="multi", default=[1, 2], format_func=lambda i: ("1st (Set)", "2nd (Chase)")[i - 1])
    phase = st.pills("Phase", list(PHASE_LBL), selection_mode="multi", default=list(PHASE_LBL))
    kind = st.pills("Pace / spin", ["pace", "spin"], selection_mode="multi", default=["pace", "spin"])
    style = st.pills("Bowler style", STYLES, selection_mode="multi")
    hand = st.pills("Batter hand", ["Right", "Left"], selection_mode="multi", default=["Right", "Left"])
    length = st.pills("Length", LENGTHS, selection_mode="multi")
    line = st.pills("Line", LINES, selection_mode="multi")
    var = st.pills("Delivery variation", VARIATIONS, selection_mode="multi")
    min_b = st.number_input("Min balls", 10, 1000, 60, 10)
    st.form_submit_button("Run query", type="primary", width="stretch")

mask = (
    d.year.between(*yrs)
    & (d.league.isin(lg) if lg else True)
    & d.innings.isin(inns or [1, 2])
    & d.phase.isin(phase or list(PHASE_LBL))
)
scope = mask.copy()
if side == "Batting":
    mask &= (d.wide == 0)
if kind and len(kind) < 2:
    mask &= d.kind.isin(kind)
if hand and len(hand) < 2:
    mask &= d.bat_hand.isin(hand)
for col, sel in (("style", style), ("length", length), ("line", line), ("variation", var)):
    if sel:
        mask &= d[col].isin(sel)

grp_col = grp_opts[group_label]
need_cols = {
    "match_id", "year", "league", "venue", "batting_team", "batter", "bowler",
    "bat_hand", "kind", "style", "phase", "length", "line", "variation", "shot",
    "bat_runs", "conceded", "wide", "legal", "out", "model_out", "bowler_wkt",
    "raa", "waa", "impact", "wpa", "b_raa", "b_waa", "b_impact", "b_wpa",
}
if grp_col == "bowling_team":
    sub = d.loc[mask, sorted(need_cols)].copy()
    sub = attach_bowling_team(sub)
else:
    sub = d.loc[mask, sorted(need_cols)].copy()

if sub.empty:
    st.warning("No balls match these filters.")
    st.stop()

for col in ("bat_runs", "conceded", "wide", "legal"):
    sub[col] = sub[col].astype("int64")

st.caption(f"{sub[grp_col].notna().sum():,} of {len(sub):,} selected events have a recorded {group_label.lower()}. Rates use only those events.")
sub = sub[sub[grp_col].notna()].copy()

if side == "Batting":
    g = sub.groupby(grp_col, observed=True).agg(
        Matches=("match_id", "nunique"),
        Balls=("bat_runs", "size"),
        Runs=("bat_runs", "sum"),
        Outs=("out", "sum"),
        Dots=("bat_runs", lambda s: int((s == 0).sum())),
        Fours=("bat_runs", lambda s: int((s == 4).sum())),
        Sixes=("bat_runs", lambda s: int((s == 6).sum())),
        RAA=("raa", "sum"),
        WAA=("waa", "sum"),
        Impact=("impact", "sum"),
        WPA=("wpa", "sum"), WP_balls=("wpa","count"),
    )
    if (not any((style,length,line,var)) and len(kind or []) != 1 and len(hand or []) != 1
            and grp_col in {"batter","year","league","venue","batting_team","phase"}):
        events = dismissal_events(d, scope)
        if grp_col == "batter":
            labels = d[["batter_key","batter"]].drop_duplicates("batter_key").set_index("batter_key").batter
            groups = events.victim.map(labels)
            # Include matches with no balls faced in the participation count.
            extra = pd.DataFrame({"match_id":events.match_id,"batter":groups})
            extra = pd.concat([sub[["match_id","batter"]],extra],ignore_index=True)
            g["Matches"] = extra.groupby("batter",observed=True).match_id.nunique()
        else:
            groups = d.loc[events.index,grp_col]
        actual = groups.value_counts().reindex(g.index, fill_value=0)
        counted = groups[d.loc[events.index,"wide"].eq(0)].value_counts().reindex(g.index,fill_value=0)
        g["WAA"] += sub.groupby(grp_col,observed=True).model_out.sum() - counted
        for metric in ("impact","wpa"):
            loss = d.loc[events.index,"unfaced_"+metric].groupby(groups,observed=True).sum()
            name = "Impact" if metric=="impact" else "WPA"
            g[name] += loss.reindex(g.index,fill_value=0)
        g["Outs"] = actual
    else:
        st.caption("Delivery splits use dismissals allocated to balls faced. Zero-ball dismissals have no shot to analyse.")
    g = g[g.Balls >= min_b].copy()
    g["SR"] = 100.0 * g.Runs / g.Balls
    g["Avg"] = g.Runs / g.Outs.replace(0, np.nan)
    g["Dot %"] = 100.0 * g.Dots / g.Balls
    g["Bnd %"] = 100.0 * (g.Fours + g.Sixes) / g.Balls
    g["NB SR"] = non_boundary_sr(g.Runs, g.Balls, g.Fours, g.Sixes)
    g["BpB"] = np.where((g.Fours + g.Sixes) > 0, g.Balls / (g.Fours + g.Sixes), np.nan)
    g["Bp6"] = np.where(g.Sixes > 0, g.Balls / g.Sixes, np.nan)
    g["RAA/100"] = 100.0 * g.RAA / g.Balls
    g["WPA/100"] = 100 * g.WPA / g.WP_balls.replace(0,np.nan)
    g["Impact/100"] = 100.0 * g.Impact / g.Balls
    res = g.sort_values("RAA/100", ascending=False).reset_index().rename(columns={grp_col: group_label})
    res.index += 1
    N = st.column_config.NumberColumn
    show = [group_label, "Matches", "Balls", "Runs", "Outs", "SR", "Avg", "NB SR", "Dot %", "Bnd %", "BpB", "Bp6", "RAA", "RAA/100", "WAA", "WPA", "WPA/100", "Impact/100"]
    st.dataframe(
        res[show], width="stretch", height=500,
        column_config={
            "SR": N(format="%.1f"), "Avg": N(format="%.1f"), "NB SR": N("Non-Bnd SR", format="%.1f"),
            "Dot %": N(format="%.1f"), "Bnd %": N(format="%.1f"), "BpB": N(format="%.1f"), "Bp6": N(format="%.1f"),
            "RAA": N(format="%+.1f"), "RAA/100": N(format="%+.1f"), "WAA": N(format="%+.2f"),
            "WPA": N(format="%+.2f"), "WPA/100": N(format="%+.2f"), "Impact/100": N(format="%+.1f"),
        },
    )
else:
    lb = sub[sub.legal == 1]
    lb_g = lb.groupby(grp_col, observed=True).agg(
        Dots=("conceded", lambda s: int((s == 0).sum())),
        Fours=("bat_runs", lambda s: int((s == 4).sum())),
        Sixes=("bat_runs", lambda s: int((s == 6).sum())),
    )
    nw = sub[sub.wide == 0].groupby(grp_col, observed=True).agg(
        NW=("legal", "size"), RAA=("b_raa", "sum"), WAA=("b_waa", "sum"), Impact=("b_impact", "sum"), WPA=("b_wpa", "sum"), WP_balls=("b_wpa","count")
    )
    g = sub.groupby(grp_col, observed=True).agg(
        Matches=("match_id", "nunique"), Legal=("legal", "sum"), Runs=("conceded", "sum"), Wkts=("bowler_wkt", "sum")
    ).join(lb_g).join(nw)
    g = g[g.Legal >= min_b].copy()
    g["Econ"] = 6.0 * g.Runs / g.Legal
    g["NB Econ"] = non_boundary_econ(g.Runs, g.Legal, g.Fours, g.Sixes, illegal_boundary_runs(sub, grp_col).reindex(g.index))
    g["Avg"] = g.Runs / g.Wkts.replace(0, np.nan)
    g["Balls/wkt"] = g.Legal / g.Wkts.replace(0, np.nan)
    g["Dot %"] = 100.0 * g.Dots / g.Legal
    g["Bnd %"] = 100.0 * (g.Fours + g.Sixes) / g.Legal
    g["RAA/100"] = 100.0 * g.RAA / g.NW.clip(lower=1)
    g["WPA/100"] = 100 * g.WPA / g.WP_balls.replace(0,np.nan)
    g["Impact/100"] = 100.0 * g.Impact / g.NW.clip(lower=1)
    res = g.sort_values("RAA/100", ascending=False).reset_index().rename(columns={grp_col: group_label})
    res.index += 1
    N = st.column_config.NumberColumn
    show = [group_label, "Matches", "Legal", "Runs", "Wkts", "Econ", "NB Econ", "Avg", "Balls/wkt", "Dot %", "Bnd %", "RAA", "RAA/100", "WAA", "WPA", "WPA/100", "Impact/100"]
    st.dataframe(
        res[show], width="stretch", height=500,
        column_config={
            "Legal": N("Balls"), "Econ": N(format="%.2f"), "NB Econ": N("Non-Bnd Econ", format="%.2f"),
            "Avg": N(format="%.1f"), "Balls/wkt": N(format="%.1f"), "Dot %": N(format="%.1f"), "Bnd %": N(format="%.1f"),
            "RAA": N("RAA saved", format="%+.1f"), "RAA/100": N("RAA saved/100", format="%+.1f"),
            "WAA": N(format="%+.2f"), "WPA": N(format="%+.2f"), "WPA/100": N(format="%+.2f"), "Impact/100": N(format="%+.1f"),
        },
    )

st.caption(f"{len(res):,} groups matching filters ({len(sub):,} balls).")
st.download_button(
    "Download table as CSV",
    data=res.to_csv(index=False),
    file_name=f"stat_builder_{side.lower()}_{group_label.lower().replace(' ', '_')}.csv",
    mime="text/csv",
)
footer()
