from html import escape
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
from lib import (
    DIV_MID, EXPLORER_PHASES as PHASE_LBL, SURFACE, TEAM_ALIASES,
    balls, footer, header, norm_team_series, pillar_csv, section_head, signed, tiles,
)
from matchup_profile import (
    BATTER_GRADE_NOTE, GRADE_COLORS, GRADE_ORDER,
    additive_match_projection, bowler_vs_xi_traps, classify_batter_roles,
    contextual_form_signal, squad_structural_audit, squad_weapon_matrix,
)

STYLES = ["Pace", "OB", "LB", "SLA", "LWS"]
STYLE_FULL = {
    "Pace": "Pace",
    "OB": "Off-spin (OB)",
    "LB": "Leg-spin (LB)",
    "SLA": "Left-arm orthodox (SLA)",
    "LWS": "Left-arm wrist spin (LWS)",
}

header(
    "Opposition match pack",
    "Build a 1-page pre-match scouting sheet for an opposition XI (or your own squad) with style matchups, "
    "weak zones, bowler usage, and an exportable coach brief.",
    eyebrow="Match day",
)

d = balls()
if d is None:
    st.info("This page needs the ball-by-ball table. Build it with `python metrics/ball_tags.py`, then reload.")
    st.stop()

y0, y1 = int(d.year.min()), int(d.year.max())

# Selector controls
c1, c2, c3 = st.columns([1.2, 1.5, 1.8])
lg = c1.multiselect("League", sorted(d.league.cat.categories), default=["IPL"] if "IPL" in d.league.cat.categories else None)
yrs = c2.slider("Seasons", y0, y1, (max(y0, y1 - 3), y1))

m_scope = d.year.between(*yrs) & (d.league.isin(lg) if lg else True)

# Team pre-fill helper using minimal column read with canonical team names
teams_df = d.loc[m_scope & d.batting_team.notna(), ["batting_team", "match_id"]].drop_duplicates()
teams_df["team_n"] = norm_team_series(teams_df["batting_team"])
team_counts = teams_df.groupby("team_n")["match_id"].nunique()
teams = sorted(team_counts[team_counts >= 3].index.tolist())
prefill_team = c3.selectbox("Pre-fill squad from team (optional)", ["Custom selection"] + teams)

bat_pool = sorted(d.loc[m_scope & (d.wide == 0), "batter"].value_counts().loc[lambda s: s >= 30].index.tolist())
bowl_pool = sorted(d.loc[m_scope, "bowler"].value_counts().loc[lambda s: s >= 30].index.tolist())

default_bats = [n for n in ["Rohit Sharma", "Virat Kohli", "Suryakumar Yadav", "Rishabh Pant", "Hardik Pandya", "Shivam Dube", "Rinku Singh"] if n in bat_pool][:7]
default_bowls = [n for n in ["Jasprit Bumrah", "Arshdeep Singh", "Rashid Khan", "Kuldeep Yadav", "Sunil Narine", "Varun Chakravarthy"] if n in bowl_pool][:6]

if prefill_team != "Custom selection":
    # Batters who batted for `prefill_team`; bowlers who bowled in matches involving `prefill_team` for the other side
    team_variants = [prefill_team] + [k for k, v in TEAM_ALIASES.items() if v == prefill_team]
    t_matches = d.loc[m_scope & d.batting_team.isin(team_variants), "match_id"].unique()
    sub = d.loc[m_scope & d.match_id.isin(t_matches), ["batting_team", "batter", "bowler", "wide"]]
    t_bats = sub[sub.batting_team.isin(team_variants) & (sub.wide == 0)]["batter"].value_counts().head(7).index.tolist()
    t_bowls = sub[~sub.batting_team.isin(team_variants)]["bowler"].value_counts().head(6).index.tolist()
    if t_bats:
        default_bats = [b for b in t_bats if b in bat_pool] or default_bats
    if t_bowls:
        default_bowls = [b for b in t_bowls if b in bowl_pool] or default_bowls

s1, s2 = st.columns(2)
pick_bats = s1.multiselect("Batters to scout (up to 8)", bat_pool, default=default_bats, max_selections=8)
pick_bowls = s2.multiselect("Bowlers to scout (up to 7)", bowl_pool, default=default_bowls, max_selections=7)

if not pick_bats and not pick_bowls:
    st.caption("Select at least one batter or bowler to generate the match pack.")
    st.stop()

COLS = [
    "match_id", "innings", "year", "batter", "bowler", "bat_hand", "kind", "style",
    "phase", "length", "line", "zone", "variation", "bat_runs", "conceded",
    "wide", "legal", "out", "bowler_wkt", "balls_before", "entry_ball", "raa", "waa", "impact", "b_raa", "b_impact", "wpa", "b_wpa",
]
sub_mask = m_scope & (d.batter.isin(pick_bats) | d.bowler.isin(pick_bowls))
df = d.loc[sub_mask, COLS].copy()
for col in ("bat_runs", "conceded", "wide", "legal"):
    df[col] = df[col].astype("int64")

# ---------------------------------------------------------------- Batter summaries
bat_rows = []
style_cells = []
if pick_bats:
    bdf = df[(df.wide == 0) & df.batter.isin(pick_bats)]
    for bat in pick_bats:
        x = bdf[bdf.batter == bat]
        if x.empty:
            continue
        hand = x.bat_hand.dropna().mode()
        hand_s = f"{hand.iloc[0][0]}HB" if len(hand) else "–"
        entry = (x.groupby(["match_id", "innings"], observed=True).entry_ball.first().median() - 1) // 6 + 1

        # Phase RAA/100
        ph = x.groupby("phase", observed=True).agg(b=("bat_runs", "size"), raa=("raa", "sum"))
        ph = ph[ph.b >= 15]
        ph["r100"] = 100 * ph.raa / ph.b
        best_ph = PHASE_LBL[ph.r100.idxmax()].split(" (")[0] if len(ph) else "–"
        weak_ph = PHASE_LBL[ph.r100.idxmin()].split(" (")[0] if len(ph) else "–"

        # Style breakdown for heatmap + weakness
        st_g = x.groupby("style", observed=True).agg(b=("bat_runs", "size"), r=("bat_runs", "sum"), raa=("raa", "sum"), o=("out", "sum"))
        for st_name in STYLES:
            if st_name in st_g.index:
                row = st_g.loc[st_name]
                style_cells.append({
                    "Batter": bat, "Style": st_name, "Balls": int(row.b),
                    "SR": round(100 * row.r / row.b, 1),
                    "RAA/100": round(100 * row.raa / row.b, 1) if row.b >= 15 else np.nan,
                    "Outs": int(row.o),
                })
            else:
                style_cells.append({"Batter": bat, "Style": st_name, "Balls": 0, "SR": np.nan, "RAA/100": np.nan, "Outs": 0})
        st_ok = st_g[st_g.b >= 20].copy()
        if len(st_ok):
            st_ok["r100"] = 100 * st_ok.raa / st_ok.b
            weak_style = f"{st_ok.r100.idxmin()} ({st_ok.r100.min():+.0f} RAA/100)"
        else:
            weak_style = "–"

        # Weakest length & line (min 15 balls)
        # Evaluate the joint cell the coach would ask a bowler to deliver.
        cells = x.groupby(["length", "line"], observed=True).agg(
            balls=("bat_runs", "size"), raa=("raa", "sum"), matches=("match_id", "nunique")
        )
        cells = cells[(cells.balls >= 15) & (cells.matches >= 3)].copy()
        cells["rate"] = 100 * cells.raa / cells.balls
        zone = "Insufficient joint sample"
        if len(cells):
            (length, line) = cells.rate.idxmin()
            z = cells.loc[(length, line)]
            zone = f"{length} · {line} ({int(z.balls)} balls, {int(z.matches)} matches, {z.rate:+.1f} RAA/100)"

        zn = x.dropna(subset=["zone"]).groupby("zone", observed=True)["bat_runs"].sum()
        top_zone = f"{zn.idxmax()} ({100 * zn.max() / max(zn.sum(), 1):.0f}%)" if len(zn) and zn.sum() > 0 else "–"

        bf = contextual_form_signal(x, side="batter", window=10)
        bat_rows.append({
            "Batter": bat, "Hand": hand_s, "Balls": len(x),
            "SR": round(100 * x.bat_runs.sum() / len(x), 1),
            "RAA/100": round(100 * x.raa.sum() / len(x), 1),
            "Form (Last 10)": bf["label"],
            "Entry over": int(round(entry)) if pd.notna(entry) else None,
            "Best phase": best_ph, "Weak phase": weak_ph,
            "Lowest style RAA/100": weak_style,
            "Lowest observed joint RAA/100": zone,
            "Top tagged run zone": top_zone,
        })

# ---------------------------------------------------------------- Bowler summaries
bowl_rows = []
if pick_bowls:
    wdf = df[df.bowler.isin(pick_bowls)]
    for bo in pick_bowls:
        x = wdf[wdf.bowler == bo]
        if x.empty:
            continue
        nw = x[x.wide == 0]
        st_m = x["style"].dropna().mode()
        style_s = st_m.iloc[0] if len(st_m) else "–"
        legal = int(x.legal.sum())
        econ = 6 * x.conceded.sum() / max(legal, 1)
        first_ov = int(x.groupby(["match_id", "innings"], observed=True).balls_before.min().median() // 6 + 1)
        ph_share = (100 * x.phase.value_counts(normalize=True)).to_dict()
        rhb = nw[nw.bat_hand == "Right"]
        lhb = nw[nw.bat_hand == "Left"]
        rhb_r = 100 * rhb.b_raa.sum() / len(rhb) if len(rhb) >= 20 else np.nan
        lhb_r = 100 * lhb.b_raa.sum() / len(lhb) if len(lhb) >= 20 else np.nan
        vars_top = x.variation.dropna().value_counts().loc[lambda v: v > 0].head(2).index.tolist()
        wf = contextual_form_signal(x, side="bowler", window=10)
        bowl_rows.append({
            "Bowler": bo, "Style": style_s, "Balls": legal,
            "Econ": round(econ, 2),
            "Wkts": int(x.bowler_wkt.sum()),
            "RAA saved/100": round(100 * nw.b_raa.sum() / max(len(nw), 1), 1),
            "Form (Last 10)": wf["label"],
            "1st over": first_ov,
            "PP%": round(ph_share.get("PP", 0.0), 0),
            "Mid%": round(ph_share.get("Mid1", 0.0) + ph_share.get("Mid2", 0.0), 0),
            "Death%": round(ph_share.get("Slog", 0.0), 0),
            "vs RHB RAA/100": round(rhb_r, 1) if pd.notna(rhb_r) else np.nan,
            "vs LHB RAA/100": round(lhb_r, 1) if pd.notna(lhb_r) else np.nan,
            "Variations": ", ".join(vars_top) if vars_top else "Unrecorded",
        })

bat_df = pd.DataFrame(bat_rows)
bowl_df = pd.DataFrame(bowl_rows)
sc_df = pd.DataFrame(style_cells)

# Headlines
if not bat_df.empty or not bowl_df.empty:
    items = []
    if not bat_df.empty:
        top_b = bat_df.sort_values("RAA/100", ascending=False).iloc[0]
        items.append(("Danger batter", top_b.Batter, f"{top_b['RAA/100']:+.1f} RAA/100 · SR {top_b.SR:.0f}", signed(top_b["RAA/100"]), None))
        if not sc_df.dropna(subset=["RAA/100"]).empty:
            st_avg = sc_df.dropna(subset=["RAA/100"]).groupby("Style")["RAA/100"].mean()
            w_st = st_avg.idxmin()
            items.append(("Unit bowling target", STYLE_FULL.get(w_st, w_st), f"{st_avg[w_st]:+.1f} mean RAA/100 across batters", None, None))
    if not bowl_df.empty:
        top_w = bowl_df.sort_values("RAA saved/100", ascending=False).iloc[0]
        items.append(("Key threat bowler", top_w.Bowler, f"{top_w['RAA saved/100']:+.1f} RAA saved/100 · Econ {top_w.Econ:.2f}", None, None))
    tiles(items, min_w=190)

# Matchup heatmap: Batters x Bowler Styles
if not sc_df.empty and sc_df["RAA/100"].notna().any():
    st.markdown("#### Batting unit vs bowling styles (RAA per 100 balls)")
    st.caption("Blue = bowler advantage (negative batter RAA/100), red = batter advantage. Cells with <15 balls are blank to prevent tiny-sample traps.")
    hm_data = sc_df.dropna(subset=["RAA/100"])
    base = alt.Chart(hm_data).encode(
        x=alt.X("Style:N", sort=STYLES, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Batter:N", sort=pick_bats, title=None),
    )
    rects = base.mark_rect(cornerRadius=4, stroke="#ffffff", strokeWidth=2).encode(
        color=alt.Color("RAA/100:Q", scale=alt.Scale(range=["#2563eb", DIV_MID, "#dc2626"], domainMid=0, interpolate="lab"), title="RAA/100"),
        tooltip=["Batter", "Style", "Balls", "SR", "Outs", alt.Tooltip("RAA/100:Q", format="+.1f")],
    )
    txt = base.mark_text(fontWeight="bold", color="#0f172a").encode(text=alt.Text("RAA/100:Q", format="+.0f"))
    st.altair_chart((rects + txt).properties(height=max(200, 38 * len(pick_bats))), width="stretch")

# Attack vs. Defence Unit Weapon Matrix + Profile-Not-Player Structural Audit
swm = squad_weapon_matrix(df, pick_bats, min_balls=15) if pick_bats else pd.DataFrame()
audit_df = squad_structural_audit(bat_df, bowl_df, swm)
role_df = classify_batter_roles(swm, bat_df)
trap_df = bowler_vs_xi_traps(swm, bowl_df, bat_df)

if not audit_df.empty:
    section_head("Additive Match Score Projection & Scenario Win Probability", "Venue 1st-Inns Anchor + Batting Unit Mod − Bowling Unit Mod, adjusted for venue dew shift")
    v_prof = pillar_csv("p2", "venue_dew_profiles_2022_2026.csv")
    v_opts = v_prof["venue_short"].tolist() + ["Custom Neutral (180 par)"]
    vp1, vp2 = st.columns([1.8, 1.2])
    v_pick = vp1.selectbox("Match venue (sets 1st-inns anchor & dew shift)", v_opts, index=0, key="mp_venue")
    if v_pick == "Custom Neutral (180 par)":
        v_par_val = float(vp2.number_input("Custom 1st-inns par", 130, 230, 180, 2, key="mp_par"))
        v_dew_val = 0.0
    else:
        v_row = v_prof[v_prof["venue_short"] == v_pick].iloc[0]
        v_par_val = float(v_row["par_1st_total"])
        v_dew_val = float(v_row["dew_shift_rpo"])
        vp2.metric("Venue anchor / Dew shift", f"{v_par_val:.0f} par", f"{v_dew_val:+.2f} RPO (2nd − 1st)")

    proj_sum, proj_wf = additive_match_projection(v_par_val, v_dew_val, bat_df, bowl_df, audit_df)
    tiles([
        ("Projected 1st inns", f"{proj_sum['proj_1st']:.0f}", f"anchor {proj_sum['venue_par']:.0f} · bat {proj_sum['bat_mod']:+.1f} · bowl {-proj_sum['bowl_mod']:+.1f}", None, None),
        ("Bat 1st Win %", f"{proj_sum['wp_bat1_pct']:.1f}%", f"after dew shift ({proj_sum['dew_runs']:+.1f} r chase edge)", None, None),
        ("Chase (Bat 2nd) Win %", f"{proj_sum['wp_chase_pct']:.1f}%", f"favours {proj_sum['fav_side']}", None, None),
        ("Confidence tier", proj_sum["confidence"], "Lean 50–58% · Moderate 58–68% · Strong 68%+", None, None),
    ], min_w=175)
    N_wf = st.column_config.NumberColumn
    st.dataframe(
        proj_wf, hide_index=True, width="stretch",
        column_config={"Runs": N_wf("Runs", format="%+.1f")},
    )

    section_head("Profile, Not Player — Squad Structural Audit", "Checks the 6 core T20 XI requirements: LHB density, PP pace, away-spin exposure, hidden Nos. 5–7 long tail, spin variety, and bookend bowling")
    st.dataframe(audit_df, hide_index=True, width="stretch")

if not swm.empty and swm["Attack Score"].notna().any():
    section_head("Batting Unit Attack / Defence Weapon Matrix", "Cells show Attack / Defence grades (Exc · Good · Avg · Med · Poor); flags shared unit vulnerabilities across the XI")
    swm_v = swm.dropna(subset=["Attack Score", "Defence Score"]).copy()
    swm_v["Overall Tier"] = (swm_v["Attack Score"] + swm_v["Defence Score"]).map(
        lambda v: "Excellent" if v >= 3 else "Good" if v >= 1 else "Average" if v == 0 else "Mediocre" if v >= -2 else "Poor"
    )
    w_order = ["PP Pace (1–6)", "Hard Lengths (BoL/Short)", "Death Pace (16–20)", "Slower / Cutters", "Away-Turning Spin", "Off-Spin (OB)", "Left-Arm Orthodox (SLA)", "Leg-Spin (LB)"]
    base_w = alt.Chart(swm_v).encode(
        x=alt.X("Weapon:N", sort=[w for w in w_order if w in set(swm_v["Weapon"])], title=None, axis=alt.Axis(labelAngle=-15)),
        y=alt.Y("Batter:N", sort=pick_bats, title=None),
    )
    r_w = base_w.mark_rect(cornerRadius=4, stroke="#ffffff", strokeWidth=2).encode(
        color=alt.Color(
            "Overall Tier:N",
            scale=alt.Scale(domain=GRADE_ORDER, range=GRADE_COLORS),
            legend=alt.Legend(title="Overall Matchup Grade", orient="top"),
        ),
        tooltip=["Batter", "Weapon", "Attack", "Defence", "Balls", "SR", "Avg", "Shrunk RAA/100", "Shrunk WAA/100", "Tactical Read"],
    )
    t_w = base_w.mark_text(fontSize=11, fontWeight="bold", color="#0f172a").encode(text="A / D:N")
    st.altair_chart((r_w + t_w).properties(height=max(210, 40 * len(pick_bats))), width="stretch")
    st.caption(BATTER_GRADE_NOTE)

    # Shared unit weakness callout
    weak_counts = (
        swm_v[(swm_v["Attack Score"] <= -1) | (swm_v["Defence Score"] <= -1)]
        .groupby("Weapon")["Batter"]
        .apply(list)
        .reset_index(name="Vulnerable Batters")
    )
    weak_counts["Count"] = weak_counts["Vulnerable Batters"].map(len)
    shared = weak_counts[weak_counts["Count"] >= 2].sort_values("Count", ascending=False)
    if not shared.empty:
        shared["Vulnerable Batters"] = shared["Vulnerable Batters"].map(lambda xs: ", ".join(xs))
        st.markdown("**Shared unit vulnerabilities (≥2 batters graded Mediocre/Poor in Attack or Defence)**")
        st.dataframe(shared[["Weapon", "Count", "Vulnerable Batters"]], hide_index=True, width="stretch")

if not role_df.empty:
    section_head("Role-First Deployment & Exploit Plans", "Classifies each batter's matchup archetype (Spin Destroyer, Pace Enforcer, PP Attacker, Anchor) and flags mis-slotted entry overs")
    N_r = st.column_config.NumberColumn
    st.dataframe(
        role_df, hide_index=True, width="stretch",
        column_config={"Entry Over": N_r("Med Entry Ov", format="%d")},
    )

if not trap_df.empty:
    section_head("Who Bowls to Whom — Bowler-vs-XI Traps & Danger Matchups", "Cross-matches each selected bowler's style & phase role directly against the batting XI's Attack/Defence grades")
    N_t = st.column_config.NumberColumn
    st.dataframe(
        trap_df, hide_index=True, width="stretch",
        column_config={"RAA Saved/100": N_t("RAA Saved/100", format="%+.1f")},
    )

if not bat_df.empty:
    st.markdown("#### Batter-by-batter scouting evidence")
    st.caption("Line and length together, minimum 15 balls over three matches. Style is a separate split. Review footage before combining them.")
    N = st.column_config.NumberColumn
    st.dataframe(
        bat_df, hide_index=True, width="stretch",
        column_config={"SR": N(format="%.1f"), "RAA/100": N(format="%+.1f"), "Entry over": N(format="%d")},
    )

if not bowl_df.empty:
    st.markdown("#### Bowling unit usage & handedness splits")
    N = st.column_config.NumberColumn
    st.dataframe(
        bowl_df, hide_index=True, width="stretch",
        column_config={
            "Econ": N(format="%.2f"), "RAA saved/100": N(format="%+.1f"),
            "PP%": N(format="%.0f%%"), "Mid%": N(format="%.0f%%"), "Death%": N(format="%.0f%%"),
            "vs RHB RAA/100": N(format="%+.1f"), "vs LHB RAA/100": N(format="%+.1f"),
        },
    )

# Exportable HTML coach brief
def _table_html(frame):
    if frame.empty:
        return "<p>None selected.</p>"
    hdr = "".join(f"<th>{escape(str(c))}</th>" for c in frame.columns)
    rows_h = ""
    for _, r in frame.iterrows():
        cells = "".join(f"<td>{escape('–' if pd.isna(v) else str(v))}</td>" for v in r)
        rows_h += f"<tr>{cells}</tr>"
    return f"<table><thead><tr>{hdr}</tr></thead><tbody>{rows_h}</tbody></table>"

title_label = prefill_team if prefill_team != "Custom selection" else "Custom Match Pack"
html_pack = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{escape(title_label)} — Match Pack</title>
<style>
body{{font-family:system-ui,-apple-system,Segoe UI,sans-serif;max-width:1050px;margin:28px auto;padding:0 20px;color:#111827;line-height:1.5}}
h1{{margin:0 0 4px;font-size:24px}} .sub{{color:#4b5563;font-size:13px;margin-bottom:20px}}
h2{{font-size:16px;margin:22px 0 8px;border-bottom:2px solid #1f3864;padding-bottom:4px;color:#1f3864}}
table{{width:100%;border-collapse:collapse;font-size:12.5px;margin-bottom:14px}}
th,td{{border:1px solid #e5e7eb;padding:6px 8px;text-align:left}}
th{{background:#f3f4f6;font-weight:700}} tr:nth-child(even) td{{background:#fafafa}}
.foot{{margin-top:24px;font-size:11px;color:#6b7280}}
@media print{{body{{margin:0}}}}
</style></head><body>
<h1>Match Scouting Pack: {escape(title_label)}</h1>
<div class="sub">Seasons {yrs[0]}–{yrs[1]} · Leagues: {escape(', '.join(lg) if lg else 'All')} · Built from T20 Cricket Analytics</div>
<h2>Squad Structural Audit ("Profile, Not Player")</h2>
{_table_html(audit_df)}
<h2>Role-First Deployment &amp; Exploit Plans</h2>
{_table_html(role_df)}
<h2>Who Bowls to Whom — Bowler-vs-XI Traps</h2>
{_table_html(trap_df)}
<h2>Batters — Scouting evidence</h2><p>Line and length together, minimum 15 balls over three matches. Style is a separate split.</p>
{_table_html(bat_df)}
<h2>Bowlers — Phase Usage &amp; Splits</h2>
{_table_html(bowl_df)}
<div class="foot">Metric notes: RAA/100 = runs above average per 100 balls given match state (positive = good for batter in batting table, good for bowler in bowling table).</div>
</body></html>"""

d1, d2, _ = st.columns([1.2, 1.2, 3])
d1.download_button(
    "Download printable HTML brief",
    data=html_pack,
    file_name=f"match_pack_{title_label.lower().replace(' ', '_')}.html",
    mime="text/html",
)
if not bat_df.empty:
    d2.download_button(
        "Download batter plan CSV",
        data=bat_df.to_csv(index=False),
        file_name=f"batter_pack_{title_label.lower().replace(' ', '_')}.csv",
        mime="text/csv",
    )

footer()
