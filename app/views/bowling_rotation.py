import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from rotation import default_plan, sequence
from lib import (
    BLUE, EXPLORER_PHASES as PHASE_LBL, ORANGE, TEAM_ALIASES,
    attach_bowling_team, balls, footer, header, norm_team_series, section_head, signed, tiles,
)
from matchup_profile import bowling_sequence_and_ace_audit

PHASES = ["PP", "Mid1", "Mid2", "Slog"]
PHASE_CAP = {"PP": 6, "Mid1": 5, "Mid2": 5, "Slog": 4}

header(
    "20-over bowling planner",
    "Plan your 5–7 bowler rotation across Powerplay, Middle 1, Middle 2, and Death—and see projected runs conceded, wickets, and RAA saved.",
    eyebrow="Match day",
)

d = balls()
if d is None:
    st.info("Ball-by-ball table missing.")
    st.stop()

y0, y1 = int(d.year.min()), int(d.year.max())
c1, c2, c3 = st.columns([1.2, 1.4, 1.6])
leagues = sorted(d.league.cat.categories)
lg = c1.multiselect("League", leagues, default=["IPL"] if "IPL" in leagues else None)
yrs = c2.slider("Seasons", y0, y1, (max(y0, y1 - 3), y1))

m_scope = d.year.between(*yrs) & (d.league.isin(lg) if lg else True)

# Optional team prefill using normalized team names
t_sub = d.loc[m_scope & d.batting_team.notna(), ["match_id", "batting_team"]].drop_duplicates()
t_sub["team_n"] = norm_team_series(t_sub["batting_team"])
teams = sorted(t_sub.groupby("team_n")["match_id"].nunique().loc[lambda s: s >= 3].index.tolist())
prefill = c3.selectbox("Pre-fill bowling unit from team (optional)", ["Custom selection"] + teams)

bowl_pool = sorted(d.loc[m_scope, "bowler"].value_counts().loc[lambda s: s >= 30].index.tolist())
default_bowls = [b for b in ["Jasprit Bumrah", "Trent Boult", "Hardik Pandya", "Mitch Santner", "Krunal Pandya", "Deepak Chahar"] if b in bowl_pool][:6]
if not default_bowls:
    default_bowls = bowl_pool[:5]

if prefill != "Custom selection":
    # Bowlers who bowled for `prefill` (i.e. bowling_team == prefill)
    pref_m = t_sub.loc[t_sub["team_n"] == prefill, "match_id"].unique()
    bm = attach_bowling_team(d.loc[m_scope & d.match_id.isin(pref_m), ["match_id", "batting_team", "bowler"]].copy())
    bm["bow_team_n"] = norm_team_series(bm["bowling_team"])
    top_u = bm[bm["bow_team_n"] == prefill]["bowler"].value_counts().head(6).index.tolist()
    if top_u:
        default_bowls = [b for b in top_u if b in bowl_pool] or default_bowls

pick_bowls = st.multiselect("Select bowling unit (5 to 7 bowlers)", bowl_pool, default=default_bowls, max_selections=7)
if len(pick_bowls) < 5:
    st.caption("Select at least 5 bowlers to plan the 20 overs.")
    st.stop()

COLS = ["bowler", "style", "phase", "bat_hand", "conceded", "wide", "legal", "bowler_wkt", "b_raa", "b_wpa"]
df = d.loc[m_scope & d.bowler.isin(pick_bowls), COLS].copy()
for col in ("conceded", "wide", "legal"):
    df[col] = df[col].astype("int64")

# Baseline economy per phase across scope for shrinkage on sparse phase cells
base_df = d.loc[m_scope, ["phase", "conceded", "legal", "bowler_wkt"]].copy()
base_df["conceded"] = base_df["conceded"].astype("int64")
base_df["legal"] = base_df["legal"].astype("int64")
base_ph = base_df.groupby("phase", observed=True).agg(r=("conceded", "sum"), l=("legal", "sum"), w=("bowler_wkt", "sum"))
base_ph["econ"] = 6.0 * base_ph.r / base_ph.l.clip(lower=1)
base_ph["wkt_per_ov"] = 6.0 * base_ph.w / base_ph.l.clip(lower=1)

# Bowler x Phase stats with gentle prior (24 balls of phase baseline)
PRIOR_B = 24.0
stats = {}
bow_styles = {}
for bo in pick_bowls:
    sub_b = df[df.bowler == bo]
    st_m = sub_b["style"].dropna().mode()
    bow_styles[bo] = st_m.iloc[0] if len(st_m) else "–"
    for ph in PHASES:
        sp = sub_b[sub_b.phase == ph]
        leg = int(sp.legal.sum())
        runs = int(sp.conceded.sum())
        wkts = int(sp.bowler_wkt.sum())
        nw = sp[sp.wide == 0]
        raw_econ = 6.0 * runs / leg if leg else np.nan
        # Shrunk economy & wickets per over for stable projection
        p_econ = float(base_ph.loc[ph, "econ"]) if ph in base_ph.index else 8.0
        p_wpo = float(base_ph.loc[ph, "wkt_per_ov"]) if ph in base_ph.index else 0.3
        proj_econ = (runs + (PRIOR_B / 6.0) * p_econ) / ((leg + PRIOR_B) / 6.0)
        proj_wpo = (wkts + (PRIOR_B / 6.0) * p_wpo) / ((leg + PRIOR_B) / 6.0)
        raa100 = 100.0 * float(nw.b_raa.sum()) / len(nw) if len(nw) >= 12 else 0.0
        stats[(bo, ph)] = {
            "balls": leg, "raw_econ": raw_econ, "proj_econ": proj_econ,
            "proj_wpo": proj_wpo, "raa100": raa100,
        }

# Smart default 20-over greedy allocation by historical share + phase RAA
share_mat = {}
for bo in pick_bowls:
    sub_b = df[df.bowler == bo]
    tot_l = max(int(sub_b.legal.sum()), 1)
    for ph in PHASES:
        share_mat[(bo, ph)] = stats[(bo, ph)]["balls"] / tot_l

alloc = default_plan(
    pick_bowls, PHASES, PHASE_CAP,
    lambda bo, ph: 2.0 * share_mat[(bo, ph)] + 0.02 * stats[(bo, ph)]["raa100"],
)

st.markdown("#### Assign overs by phase (editable)")
st.caption("Pre-filled using each bowler's phase history and RAA saved. Adjust any cell (max 4 overs/bowler; PP=6, Mid1=5, Mid2=5, Slog=4).")

plan_df = pd.DataFrame([
    {"Bowler": bo, "Style": bow_styles[bo], "PP": alloc[bo]["PP"], "Mid1": alloc[bo]["Mid1"],
     "Mid2": alloc[bo]["Mid2"], "Slog": alloc[bo]["Slog"]}
    for bo in pick_bowls
])
ed = st.data_editor(
    plan_df,
    hide_index=True,
    width="stretch",
    disabled=["Bowler", "Style"],
    column_config={
        ph: st.column_config.NumberColumn(f"{ph} ({PHASE_CAP[ph]} max)", min_value=0, max_value=4, step=1, required=True)
        for ph in PHASES
    },
)

# Validate and compute projections
ed["Total"] = ed[PHASES].sum(axis=1)
tot_overs = int(ed["Total"].sum())
over_bowlers = ed[ed["Total"] > 4]["Bowler"].tolist()
phase_sums = {ph: int(ed[ph].sum()) for ph in PHASES}
phase_issues = [f"{ph}: {phase_sums[ph]}/{PHASE_CAP[ph]}" for ph in PHASES if phase_sums[ph] != PHASE_CAP[ph]]

if over_bowlers:
    st.warning(f"Bowler over limit (>4 overs): {', '.join(over_bowlers)}")
if tot_overs != 20 or phase_issues:
    st.info(f"Assigned {tot_overs}/20 overs · Phase totals: " + " · ".join(f"{ph} {phase_sums[ph]}/{PHASE_CAP[ph]}" for ph in PHASES))

if over_bowlers or tot_overs != 20 or phase_issues:
    st.stop()
plan = {
    row.Bowler: {ph: getattr(row, ph) for ph in PHASES}
    for row in ed.itertuples()
}
order = sequence(plan, PHASES, PHASE_CAP)
if order is None:
    st.error("These phase totals force consecutive overs. Reallocate an over before comparing projections.")
    st.stop()
with st.expander("See a feasible over-by-over sequence", expanded=True):
    st.dataframe(pd.DataFrame({
        "Over": range(1, len(order) + 1),
        "Phase": [PHASE_LBL[p] for p in PHASES for _ in range(PHASE_CAP[p])],
        "Bowler": order,
    }), hide_index=True, width="stretch")
st.caption("One feasible rotation using historical phase fit. The score is a heuristic.")

proj_runs = 0.0
proj_wkts = 0.0
proj_raa = 0.0
phase_rows = []
for ph in PHASES:
    ph_r = 0.0
    ph_w = 0.0
    ph_ov = int(ed[ph].sum())
    for r in ed.itertuples():
        ov = int(getattr(r, ph))
        if ov <= 0:
            continue
        st_cell = stats[(r.Bowler, ph)]
        ph_r += ov * st_cell["proj_econ"]
        ph_w += ov * st_cell["proj_wpo"]
        proj_raa += (ov * 6) * (st_cell["raa100"] / 100.0)
    proj_runs += ph_r
    proj_wkts += ph_w
    phase_rows.append({
        "Phase": PHASE_LBL[ph],
        "Overs": ph_ov,
        "Projected runs": round(ph_r, 1),
        "Projected econ": round(ph_r / ph_ov, 2) if ph_ov else np.nan,
        "Projected wkts": round(ph_w, 2),
    })

tiles([
    ("Assigned overs", f"{tot_overs} / 20", "target 20 overs", None, None),
    ("Projected conceded", f"{proj_runs:.0f}", f"Econ {proj_runs / max(tot_overs, 1):.2f} RPO", None, "Shrunk phase economies weighted by assigned overs"),
    ("Projected wickets", f"{proj_wkts:.1f}", "across assigned overs", None, None),
    ("Projected RAA saved", f"{proj_raa:+.1f}", "vs average bowling unit", signed(proj_raa), None),
], min_w=170)

a, b = st.columns([1.15, 1])
with a:
    st.markdown("**Phase-by-phase projection**")
    N = st.column_config.NumberColumn
    st.dataframe(
        pd.DataFrame(phase_rows), hide_index=True, width="stretch",
        column_config={"Projected runs": N(format="%.1f"), "Projected econ": N(format="%.2f"), "Projected wkts": N(format="%.2f")},
    )
    st.markdown("**Bowler × Phase reference (Actual Econ & RAA saved/100)**")
    ref_rows = []
    for bo in pick_bowls:
        d_row = {"Bowler": bo, "Style": bow_styles[bo]}
        for ph in PHASES:
            sc = stats[(bo, ph)]
            d_row[f"{ph} Econ"] = round(sc["raw_econ"], 2) if pd.notna(sc["raw_econ"]) else np.nan
            d_row[f"{ph} RAA/100"] = round(sc["raa100"], 1) if sc["balls"] >= 12 else np.nan
        ref_rows.append(d_row)
    st.dataframe(pd.DataFrame(ref_rows), hide_index=True, width="stretch")
with b:
    st.markdown("**Overs distribution across phases**")
    melt_df = ed.melt(id_vars=["Bowler"], value_vars=PHASES, var_name="Phase", value_name="Overs")
    melt_df = melt_df[melt_df.Overs > 0]
    st.altair_chart(
        alt.Chart(melt_df).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X("Phase:N", sort=PHASES, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Overs:Q", title="Overs"),
            color=alt.Color("Bowler:N", title=None, legend=alt.Legend(orient="bottom")),
            tooltip=["Bowler", "Phase", "Overs"],
        ).properties(height=360),
        width="stretch",
    )

# ---------------- Pathivan Over-by-Over Bowling Sequence Matrix & Unused-Ace Audit ----------------
section_head("Season Bowling Sequence Matrix & Unused-Ace-Overs Audit", "Visualize Overs 1–20 across every match in a season to spot rigid templates vs adaptive matchup usage and unused ace overs")
seq_teams = sorted(t_sub["team_n"].dropna().unique().tolist())
if seq_teams:
    sq1, sq2, sq3 = st.columns([1.4, 1.0, 1.4])
    seq_tm = sq1.selectbox("Team to audit", seq_teams, index=0, key="seq_tm")
    seq_yrs = sorted(d.loc[m_scope, "year"].dropna().unique().astype(int), reverse=True)
    seq_yr = sq2.selectbox("Season", seq_yrs, index=0, key="seq_yr")
    tm_vars = [seq_tm] + [k for k, v in TEAM_ALIASES.items() if v == seq_tm]
    seq_slice = d.loc[
        (d.year == seq_yr) & (d.league.isin(lg) if lg else True),
        ["match_id", "innings", "batting_team", "bowler", "balls_before", "legal", "wide", "conceded", "bowler_wkt", "b_raa"],
    ]
    ov_grid, ace_audit = bowling_sequence_and_ace_audit(seq_slice, tm_vars)
    if not ov_grid.empty:
        bow_opts = ["Highlight none (show all)"] + sorted(ov_grid["bowler"].dropna().unique().tolist())
        hi_bow = sq3.selectbox("Highlight bowler across Overs 1–20", bow_opts, index=0, key="seq_hi")
        ov_grid["Highlighted"] = ov_grid["bowler"] == hi_bow if hi_bow != "Highlight none (show all)" else False
        ov_grid["Short"] = ov_grid["bowler"].astype(str).map(lambda s: s.split()[-1][:8])
        m_ord = ov_grid["Match"].drop_duplicates().tolist()
        base_sq = alt.Chart(ov_grid).encode(
            x=alt.X("over_num:O", title="Over (1–20)", sort=list(range(1, 21))),
            y=alt.Y("Match:N", sort=m_ord, title=None),
        )
        if hi_bow != "Highlight none (show all)":
            r_sq = base_sq.mark_rect(cornerRadius=3, stroke="#ffffff", strokeWidth=1.5).encode(
                color=alt.condition(alt.datum.Highlighted, alt.value(ORANGE), alt.value("#e2e8f0")),
                tooltip=["Match", "over_num", "bowler"],
            )
            t_sq = base_sq.mark_text(fontSize=9, fontWeight="bold").encode(
                text="Short:N",
                color=alt.condition(alt.datum.Highlighted, alt.value("#ffffff"), alt.value("#64748b")),
            )
        else:
            r_sq = base_sq.mark_rect(cornerRadius=3, stroke="#ffffff", strokeWidth=1.5).encode(
                color=alt.Color("bowler:N", legend=None),
                opacity=alt.value(0.28),
                tooltip=["Match", "over_num", "bowler"],
            )
            t_sq = base_sq.mark_text(fontSize=9, color="#0f172a").encode(text="Short:N")
        st.altair_chart((r_sq + t_sq).properties(height=max(240, 28 * len(m_ord))), width="stretch")

        st.markdown(f"**Unused-Ace-Overs Captaincy Audit · {seq_tm} ({seq_yr})**")
        if not ace_audit.empty:
            st.dataframe(ace_audit, hide_index=True, width="stretch")
        else:
            st.caption("No frontline ace finished with unused overs in a completed ≥18-over innings this season.")

footer()
