"""Pillar 1 — Franchise Auction War Room (Open Full-Width Light Layout)."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from lib import (DATA,
    BAD, BLUE, GOOD, INK, MUTED, ORANGE, build_printable_brief_html,
    footer, header, pillar_csv, section_head, tiles,
)
from matchup_profile import PXIB_ORDER, SFRO_ORDER, cap_risk_label, pxib_tier, role_difficulty_flag, sfro_tier

header(
    "Auction war room",
    "IPL auction valuation built on Match Involvement × Archetype WAR, walk-forward market pricing bands, cheap substitutes, walk-away ceilings, and a 300-run Big Stack Monte Carlo.",
    eyebrow="Auction & Squad · Pillar 1",
)

val = pillar_csv("p1", "valuation_2027.csv")
scar = pillar_csv("p1", "archetype_scarcity_2020_2027.csv")
bt = pillar_csv("p1", "market_model_backtest.csv")
alts = pillar_csv("p1", "cheap_alternatives_2027.csv")
ceil = pillar_csv("p1", "max_bid_ceilings_2027.csv")
sim = pillar_csv("p1", "big_stack_simulation.csv")
draws = pillar_csv("p1", "big_stack_simulation_draws.csv")

big_row = sim.loc[sim["strategy"] == "Weston_Big_Stack"].iloc[0]
marq_row = sim.loc[sim["strategy"] == "Aggressive_Marquee"].iloc[0]
N = st.column_config.NumberColumn

tiles([
    ("Historical IPL sales", "802", "2020–2027 normalized to ₹120 Cr", None, None),
    ("Walk-forward price r", f"{bt['spearman_r'].mean():.3f}", f"{bt['band_70_coverage'].mean()*100:.1f}% coverage on 70% bands", None, None),
    ("Big Stack vs Marquee", f"+{big_row['mean_squad_war'] - marq_row['mean_squad_war']:.2f} WAR", f"{big_row['mean_war_per_10cr']:.2f} vs {marq_row['mean_war_per_10cr']:.2f} WAR/₹10Cr", GOOD, None),
    ("Stage 3 skill match", f"{int(val['s3_matched'].sum())} / {len(val)}", "opponent-adjusted ratings", None, None),
], min_w=190)

# ---------------------------------------------------------------- 1. Fair Value vs Market (Open)
section_head("1. Fair Auction Value vs. Market Price", "Filter by status, role slot, origin, or search any player — all metrics shown openly")

auc = val[val["status"] != "Core"].copy()
auc["Fair (₹ Cr)"] = (auc["fair_value_lakh"] / 100.0).round(2)
auc["Price (₹ Cr)"] = (auc["ref_price_lakh"] / 100.0).round(2)
auc["Surplus (₹ Cr)"] = (auc["surplus_lakh"] / 100.0).round(2)
auc["Origin"] = np.where(auc["is_overseas"] == 1, "Overseas", "Indian")
auc["PXIB Tier"] = auc["Price (₹ Cr)"].map(pxib_tier)
auc["S-FRO Tier"] = auc["war_ce"].map(sfro_tier)
_cap_res = [cap_risk_label(pr, 120.0) for pr in auc["Price (₹ Cr)"]]
auc["Cap %"] = [r[0] for r in _cap_res]
auc["Cap Risk"] = [r[1] for r in _cap_res]
auc["Role Guardrail"] = [
    role_difficulty_flag(sl, pr, ev)
    for sl, pr, ev in zip(auc["slot"], auc["Price (₹ Cr)"], auc["evidence_tier"])
]

f1, f2, f3, f4, f5 = st.columns([1.4, 1.0, 1.0, 0.9, 1.2])
q_name = f1.text_input("Search player or team", placeholder="e.g. Unadkat, DC, Hebbar…")
st_f = f2.multiselect("Status", ["Bought", "Unsold"], default=["Bought", "Unsold"])
sl_f = f3.multiselect("Slot", sorted(auc["slot"].dropna().unique()), placeholder="All slots")
os_f = f4.selectbox("Origin", ["All", "Indian", "Overseas"])
ev_f = f5.multiselect("Evidence tier", sorted(auc["evidence_tier"].dropna().unique()), placeholder="All tiers")

sub = auc[auc["status"].isin(st_f)].copy()
if sl_f:
    sub = sub[sub["slot"].isin(sl_f)]
if os_f != "All":
    sub = sub[sub["Origin"] == os_f]
if ev_f:
    sub = sub[sub["evidence_tier"].isin(ev_f)]
if q_name.strip():
    pat = q_name.strip().lower()
    sub = sub[sub["name"].str.lower().str.contains(pat, na=False) | sub["team"].astype(str).str.lower().str.contains(pat, na=False)]

disp_auc = sub[[
    "name", "team", "status", "slot", "Origin", "S-FRO Tier", "involvement_balls",
    "war_p50", "war_p10", "war_p90", "war_ce", "Fair (₹ Cr)", "Price (₹ Cr)", "Cap %", "Surplus (₹ Cr)", "PXIB Tier", "Cap Risk", "evidence_tier",
]].sort_values("Surplus (₹ Cr)", ascending=False).rename(columns={
    "name": "Player", "team": "Team", "status": "Status", "slot": "Slot",
    "involvement_balls": "Exp Balls", "war_p50": "WAR (P50)", "war_p10": "P10", "war_p90": "P90",
    "war_ce": "Risk-Adj WAR", "evidence_tier": "Evidence",
})

b_col1, b_col2, b_col3 = st.columns([1.6, 1.3, 3.0])
brief_html = build_printable_brief_html(
    title="IPL Auction Valuation & Walk-Away GM Brief",
    subtitle=f"Filtered pool: {len(disp_auc)} players · Status: {', '.join(st_f) or 'All'} · Origin: {os_f}",
    kpis=[
        ("Historical sales", "802", "2020–2027 (₹120 Cr basis)"),
        ("Walk-forward r", f"{bt['spearman_r'].mean():.3f}", f"{bt['band_70_coverage'].mean()*100:.1f}% on 70% bands"),
        ("Big Stack edge", f"+{big_row['mean_squad_war'] - marq_row['mean_squad_war']:.2f} WAR", "vs Aggressive Marquee"),
        ("Filtered targets", f"{len(disp_auc)}", f"Top surplus: {disp_auc['Surplus (₹ Cr)'].max():+.2f} Cr" if len(disp_auc) else "—"),
    ],
    sections=[
        ("Top Positive-Surplus Targets (Filtered Pool)", "Sorted by Fair Value minus Market/Reserve Price.", disp_auc.head(15)),
        ("Cheap Substitutes (≥80% WAR at ≤50% Cost)", "High-value reallocation pairs.", alts[alts["alt_name"] != "None"][["target", "slot", "target_cost_cr", "alt_name", "alt_cost_cr", "war_retained_pct", "purse_freed_cr"]].head(10)),
        ("Walk-Away Bid Ceilings", "Maximum rational bid before opportunity cost turns negative.", ceil[["team", "target", "slot", "verdict"]].assign(Paid_Cr=(ceil["actual_paid_lakh"] / 100).round(2), Ceiling_Cr=(ceil["max_bid_ceiling_lakh"] / 100).round(2)).head(10)),
    ],
    footnote="Auction Valuation Model · Match Involvement × Archetype WAR · Jagadish Alavala",
)
b_col1.download_button("Download 1-Page GM Brief (HTML)", brief_html.encode("utf-8"), file_name="gm_auction_brief.html", mime="text/html", icon=":material/print:")
b_col2.download_button("Download Table (CSV)", disp_auc.to_csv(index=False).encode("utf-8"), file_name="auction_valuation_filtered.csv", mime="text/csv", icon=":material/download:")
b_col3.caption(f"Showing **{len(disp_auc)}** players. Below dashed diagonal = positive surplus (bargains); bubble size = expected seasonal ball involvement.")

if len(sub):
    lim = max(float(sub["Fair (₹ Cr)"].max()), float(sub["Price (₹ Cr)"].max()), 6.0) * 1.05
    diag = pd.DataFrame({"x": [0.0, lim], "y": [0.0, lim]})
    line = alt.Chart(diag).mark_line(strokeDash=[5, 4], color=MUTED).encode(x="x:Q", y="y:Q")
    pts = alt.Chart(sub).mark_circle(opacity=0.86, stroke="#ffffff", strokeWidth=0.9).encode(
        x=alt.X("Fair (₹ Cr):Q", title="Model fair auction value (₹ Cr)"),
        y=alt.Y("Price (₹ Cr):Q", title="Actual paid / reserve (₹ Cr)"),
        size=alt.Size("involvement_balls:Q", title="Season balls", scale=alt.Scale(range=[50, 340])),
        color=alt.Color("Surplus (₹ Cr):Q", scale=alt.Scale(scheme="redyellowgreen", domainMid=0)),
        tooltip=["name", "team", "status", "slot", "Origin", "war_p50", "war_ce", "Fair (₹ Cr)", "Price (₹ Cr)", "Surplus (₹ Cr)", "evidence_tier"],
    )
    st.altair_chart((line + pts).properties(height=360), width="stretch")

st.dataframe(
    disp_auc, hide_index=True, width="stretch", height=390,
    column_config={
        "Exp Balls": N("Exp Balls", format="%d"),
        "WAR (P50)": N("WAR (P50)", format="%.2f"),
        "P10": N("P10", format="%.2f"),
        "P90": N("P90", format="%.2f"),
        "Risk-Adj WAR": N("Risk-Adj WAR", format="%.2f"),
        "Fair (₹ Cr)": N("Fair (₹ Cr)", format="₹%.2f"),
        "Price (₹ Cr)": N("Price (₹ Cr)", format="₹%.2f"),
        "Cap %": N("Cap %", format="%.1f%%"),
        "Surplus (₹ Cr)": N("Surplus (₹ Cr)", format="%+.2f"),
    },
)
st.caption("**PXIB-Rate Financial Tiers** (Playing-XI Baseline ≈ ₹10.4 Cr on ₹120 Cr cap) & **Cap-% Risk**: Risk is relative to price (<2% cap = zero structural risk; >14% = franchise-defining). **7 S-FRO Tiers (`S` to `F`)** bucket players by Risk-Adjusted WAR (`war_ce`) instead of noisy 1..N ranks.")

# ---------------------------------------------------------------- 1B. Top-5 Ranked Options Per Slot & PXIB Hygiene
section_head("Top-5 Ranked Options Per Slot (Never Forced by Auction Dynamics)", "Keep ≥5 ranked targets per role so rivals cannot trap you into overpaying; flags thin-sample risk in hard roles")

r1, r2, r3 = st.columns([1.2, 1.1, 1.5])
slot_pick = r1.selectbox("Target role slot", sorted(auc["slot"].dropna().unique()), key="top5_slot")
orig_pick = r2.selectbox("Origin pool", ["All", "Indian", "Overseas"], key="top5_orig")
tier_pick = r3.multiselect("Allowed PXIB tiers", PXIB_ORDER, default=PXIB_ORDER, key="top5_tiers")

slot_pool = auc[(auc["slot"] == slot_pick) & (auc["PXIB Tier"].isin(tier_pick))].copy()
if orig_pick != "All":
    slot_pool = slot_pool[slot_pool["Origin"] == orig_pick]
slot_top = slot_pool.sort_values(["war_ce", "Surplus (₹ Cr)"], ascending=[False, False]).head(8).copy()
slot_top.insert(0, "Rank", range(1, len(slot_top) + 1))

st.dataframe(
    slot_top[["Rank", "name", "team", "status", "Origin", "war_ce", "Fair (₹ Cr)", "Price (₹ Cr)", "Surplus (₹ Cr)", "PXIB Tier", "evidence_tier", "Role Guardrail"]].rename(columns={
        "name": "Player", "team": "Team", "status": "Status", "war_ce": "Risk-Adj WAR", "evidence_tier": "Evidence",
    }),
    hide_index=True, width="stretch",
    column_config={
        "Rank": N("#", format="%d"),
        "Risk-Adj WAR": N("Risk-Adj WAR", format="%.2f"),
        "Fair (₹ Cr)": N("Fair (₹ Cr)", format="₹%.2f"),
        "Price (₹ Cr)": N("Price (₹ Cr)", format="₹%.2f"),
        "Surplus (₹ Cr)": N("Surplus (₹ Cr)", format="%+.2f"),
    },
)

px_sum = (
    auc[auc["status"] == "Bought"]
    .groupby("PXIB Tier", as_index=False)
    .agg(
        Players=("name", "size"),
        Avg_WAR=("war_ce", "mean"),
        Avg_Fair_Cr=("Fair (₹ Cr)", "mean"),
        Avg_Paid_Cr=("Price (₹ Cr)", "mean"),
        Avg_Surplus_Cr=("Surplus (₹ Cr)", "mean"),
    )
)
px_sum["_ord"] = px_sum["PXIB Tier"].map({t: i for i, t in enumerate(PXIB_ORDER)})
px_sum = px_sum.sort_values("_ord").drop(columns="_ord")
st.markdown("**IPL 2027 Bought Pool by PXIB-Rate Tier (Where Surplus Lives)**")
st.dataframe(
    px_sum, hide_index=True, width="stretch",
    column_config={
        "Players": N("Players", format="%d"),
        "Avg_WAR": N("Avg Risk-Adj WAR", format="%.2f"),
        "Avg_Fair_Cr": N("Avg Fair (₹ Cr)", format="₹%.2f"),
        "Avg_Paid_Cr": N("Avg Paid (₹ Cr)", format="₹%.2f"),
        "Avg_Surplus_Cr": N("Avg Surplus (₹ Cr)", format="%+.2f"),
    },
)

# ---------------------------------------------------------------- 2. Cheap Substitutes & Walk-Away Ceilings (Full-Width Stacked)
section_head("2. Cheap Substitutes & Franchise Walk-Away Ceilings", "Retain ≥80% projected WAR at ≤50% cost, and stop bidding once Backup B + Upgrade C beats Target A")

st.markdown("**Almost-as-Good Cheap Substitutes**")
al_valid = alts[alts["alt_name"].notna() & (alts["alt_name"] != "None")].copy()
if len(al_valid):
    al_valid["Pair"] = al_valid["target"] + " → " + al_valid["alt_name"]
    ch_a = alt.Chart(al_valid).mark_bar(color=GOOD, cornerRadiusEnd=4).encode(
        y=alt.Y("Pair:N", sort="-x", title=None),
        x=alt.X("purse_freed_cr:Q", title="Purse freed (₹ Cr)"),
        tooltip=["target", "target_cost_cr", "alt_name", "alt_cost_cr", "war_retained_pct", "purse_freed_cr"],
    ).properties(height=240)
    st.altair_chart(ch_a, width="stretch")
st.dataframe(
    alts[["target", "target_team", "slot", "target_cost_cr", "target_war", "alt_name", "alt_cost_cr", "alt_war", "war_retained_pct", "purse_freed_cr", "match_tier"]],
    hide_index=True, width="stretch",
    column_config={
        "target": "Target", "target_team": "Team", "slot": "Slot",
        "target_cost_cr": N("Cost (₹ Cr)", format="₹%.2f"), "target_war": N("Target WAR", format="%.2f"),
        "alt_name": "Substitute", "alt_cost_cr": N("Sub Cost (₹ Cr)", format="₹%.2f"),
        "alt_war": N("Sub WAR", format="%.2f"), "war_retained_pct": N("WAR Kept %", format="%.1f%%"),
        "purse_freed_cr": N("Purse Freed (₹ Cr)", format="₹%.2f"), "match_tier": "Match Tier",
    },
)

st.markdown("**Walk-Away Bid Ceilings (Opportunity Cost Rule)**")
c_disp = ceil.copy()
c_disp["Paid (₹ Cr)"] = (c_disp["actual_paid_lakh"] / 100.0).round(2)
c_disp["Ceiling (₹ Cr)"] = (c_disp["max_bid_ceiling_lakh"] / 100.0).round(2)
c_disp["Gap (₹ Cr)"] = (c_disp["overpay_vs_ceiling_lakh"] / 100.0).round(2)
c_disp["Reallocation (B + C)"] = c_disp["backup_b"].astype(str) + " + " + c_disp["upgrade_c"].astype(str)
st.dataframe(
    c_disp[["team", "target", "slot", "Paid (₹ Cr)", "Ceiling (₹ Cr)", "Gap (₹ Cr)", "Reallocation (B + C)", "verdict"]],
    hide_index=True, width="stretch",
    column_config={
        "team": "Team", "target": "Target", "slot": "Slot", "verdict": "Verdict",
        "Paid (₹ Cr)": N("Paid (₹ Cr)", format="₹%.2f"),
        "Ceiling (₹ Cr)": N("Ceiling (₹ Cr)", format="₹%.2f"),
        "Gap (₹ Cr)": N("Overpay (₹ Cr)", format="%+.2f"),
    },
)

# ---------------------------------------------------------------- 3. Scarcity Curves & Walk-Forward Backtest (Full-Width Stacked)
section_head("3. Archetype Scarcity Curves & Walk-Forward Backtest", "8-year normalized ₹120 Cr distributions and zero-leakage chronological validation")

sc_plot = scar.copy()
sc_plot["Median (₹ Cr)"] = (sc_plot["median_equiv_120cr_lakh"] / 100.0).round(2)
sc_plot["P75 (₹ Cr)"] = (sc_plot["p75_equiv_120cr_lakh"] / 100.0).round(2)
sc_plot["P90 (₹ Cr)"] = (sc_plot["p90_equiv_120cr_lakh"] / 100.0).round(2)
bar_p90 = alt.Chart(sc_plot).mark_bar(opacity=0.28, cornerRadiusEnd=3).encode(
    y=alt.Y("archetype:N", sort="-x", title=None),
    x=alt.X("P90 (₹ Cr):Q", title="Normalized auction price (₹ Cr on ₹120 Cr purse)"),
    color=alt.Color("origin:N", scale=alt.Scale(domain=["Indian", "Overseas"], range=[BLUE, ORANGE]), title="Origin"),
    tooltip=["archetype", "sales_count", "Median (₹ Cr)", "P75 (₹ Cr)", "P90 (₹ Cr)", "share_above_5cr"],
)
bar_p75 = alt.Chart(sc_plot).mark_bar(opacity=0.62, cornerRadiusEnd=3).encode(
    y=alt.Y("archetype:N", sort="-x"), x="P75 (₹ Cr):Q",
    color=alt.Color("origin:N", scale=alt.Scale(domain=["Indian", "Overseas"], range=[BLUE, ORANGE]), legend=None),
)
dot_med = alt.Chart(sc_plot).mark_point(filled=True, size=90, color=INK).encode(
    y=alt.Y("archetype:N", sort="-x"), x="Median (₹ Cr):Q",
)
st.altair_chart((bar_p90 + bar_p75 + dot_med).properties(height=300), width="stretch")

bt_disp = bt.copy()
bt_disp["Model MAE"] = (bt_disp["model_mae_lakh"] / 100.0).round(2)
bt_disp["Naive MAE"] = (bt_disp["naive_median_mae_lakh"] / 100.0).round(2)
bt_disp["70% Band Cov"] = (bt_disp["band_70_coverage"] * 100.0).round(1)
st.markdown("**Chronological Walk-Forward Pricing Backtest**")
st.dataframe(
    bt_disp[["test_year", "train_sales", "test_sales", "Model MAE", "Naive MAE", "spearman_r", "70% Band Cov"]],
    hide_index=True, width="stretch",
    column_config={
        "test_year": N("Test Year", format="%d"), "train_sales": N("Train Sales", format="%d"),
        "test_sales": N("Test Sales", format="%d"), "Model MAE": N("Model MAE (₹ Cr)", format="₹%.2f"),
        "Naive MAE": N("Naive MAE (₹ Cr)", format="₹%.2f"), "spearman_r": N("Spearman r", format="%.3f"),
        "70% Band Cov": N("70% Band Coverage", format="%.1f%%"),
    },
)

# ---------------------------------------------------------------- 4. 300-Run Paired Big Stack Simulator (Full-Width Stacked)
section_head("4. 300-Run Paired Monte Carlo Auction Simulator", "SRH ₹40.15 Cr purse competing against 9 rival franchises on identical random price draws")

d_plot = draws.copy()
d_plot["Strategy"] = d_plot["strategy"].str.replace("_", " ")
box = alt.Chart(d_plot).mark_boxplot(extent="min-max", size=48).encode(
    x=alt.X("Strategy:N", title=None, axis=alt.Axis(labelAngle=0)),
    y=alt.Y("squad_war:Q", scale=alt.Scale(zero=False), title="Total projected squad WAR"),
    color=alt.Color("Strategy:N", scale=alt.Scale(range=[BAD, BLUE, GOOD]), legend=None),
).properties(height=290)
st.altair_chart(box, width="stretch")

st.dataframe(
    sim[["strategy", "mean_squad_war", "p10_squad_war", "p90_squad_war", "mean_spent_cr", "mean_closing_cr", "mean_war_per_10cr", "top3_prob_pct", "purse_trap_pct"]],
    hide_index=True, width="stretch",
    column_config={
        "strategy": "Strategy",
        "mean_squad_war": N("Mean WAR", format="%.2f"),
        "p10_squad_war": N("P10 WAR", format="%.2f"),
        "p90_squad_war": N("P90 WAR", format="%.2f"),
        "mean_spent_cr": N("Spent (₹ Cr)", format="₹%.2f"),
        "mean_closing_cr": N("Closing (₹ Cr)", format="₹%.2f"),
        "mean_war_per_10cr": N("WAR / ₹10 Cr", format="%.2f"),
        "top3_prob_pct": N("Top-3 %", format="%.1f%%"),
        "purse_trap_pct": N("Purse Trap %", format="%.1f%%"),
    },
)
st.caption("Honest caveats: Core retention prices are not itemized in public trackers; leadership, injury status, and brand value sit outside on-field WAR; rivals do not counter-adapt in the unilateral simulation.")

# ---------------------------------------------------------------- 5. Multi-Format Workload & 3-Format Rest Risk (7.55M-Ball Lake)
# counts bcci.tv matches only, so the file is kept out of the repo: the hosted page ends here
if not (DATA / "pillars" / "p1" / "bowler_multiformat_workload.csv").exists():
    footer()
    st.stop()
section_head("5. Multi-Format Bowler Workload & 3-Format Rest Risk (2025–2026)", "Cumulative overs bowled across Tests, Multi-day, ODIs, and T20s (ID-deduplicated) — objective workload proxy for auction availability risk")
wl_df = pillar_csv("p1", "bowler_multiformat_workload.csv")
w_f1, w_f2, w_f3 = st.columns([1.4, 1.1, 1.3])
wl_q = w_f1.text_input("Search bowler workload", placeholder="e.g. Bumrah, Archer, Siraj, Ellis…", key="wl_q")
wl_kind = w_f2.multiselect("Bowling type", sorted(wl_df["bowling_type"].dropna().unique()), placeholder="Pace & Spin", key="wl_kind")
wl_risk = w_f3.multiselect("Workload risk tier", sorted(wl_df["workload_risk"].dropna().unique()), placeholder="All tiers", key="wl_risk")

wl_sub = wl_df.copy()
if wl_q.strip():
    wl_sub = wl_sub[wl_sub["bowler"].str.lower().str.contains(wl_q.strip().lower(), na=False)]
if wl_kind:
    wl_sub = wl_sub[wl_sub["bowling_type"].isin(wl_kind)]
if wl_risk:
    wl_sub = wl_sub[wl_sub["workload_risk"].isin(wl_risk)]

st.dataframe(
    wl_sub.head(50), hide_index=True, width="stretch", height=360,
    column_config={
        "bowler": "Bowler", "bowling_type": "Type",
        "red_ball_overs": N("Red-Ball Ov", format="%.1f"),
        "odi_overs": N("50-Over Ov", format="%.1f"),
        "t20_overs": N("T20/100 Ov", format="%.1f"),
        "total_overs": N("Total Overs", format="%.1f"),
        "intl_formats": N("Intl Formats", format="%d"),
        "formats_played": N("Formats", format="%d"),
        "matches_25_26": N("Matches", format="%d"),
        "workload_risk": "Availability / Load Risk",
    },
)
st.caption("White-ball specialists carry near-zero 3-format international rest risk; apply a steeper availability discount when a frontline spinner or high-cap (>10% purse) pacer carries heavy multi-format load.")

footer()
