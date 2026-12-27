"""Pillar 1 — Franchise Auction War Room (Dan Weston Methodology)."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from lib import BAD, BLUE, GOOD, ORANGE, WARN, build_printable_brief_html, footer, header, pillar_csv, tiles

header(
    "Auction war room",
    "Dan Weston-style IPL auction valuation: Match Involvement × Archetype WAR, walk-forward market pricing bands, cheap substitutes, walk-away ceilings, and a 300-run Big Stack simulator.",
    eyebrow="GM & Auction · Pillar 1",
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

tiles([
    ("Historical IPL sales", "802", "2020–2027 normalized to ₹120 Cr", None, None),
    ("Walk-forward price r", f"{bt['spearman_r'].mean():.3f}", f"{bt['band_70_coverage'].mean()*100:.1f}% coverage on 70% bands", None, None),
    ("Big Stack vs Marquee", f"+{big_row['mean_squad_war'] - marq_row['mean_squad_war']:.2f} WAR", f"{big_row['mean_war_per_10cr']:.2f} vs {marq_row['mean_war_per_10cr']:.2f} WAR/₹10Cr", None, None),
    ("Stage 3 skill match", f"{int(val['s3_matched'].sum())} / {len(val)}", "opponent-adjusted ratings", None, None),
], min_w=190)

t1, t2, t3, t4 = st.tabs([
    "Fair value vs market",
    "Scarcity & backtest",
    "Cheap subs & ceilings",
    "Big Stack simulator",
])

with t1:
    auc = val[val["status"] != "Core"].copy()
    c1, c2, c3, c4 = st.columns([1.1, 1.1, 1.1, 1.4])
    st_f = c1.multiselect("Status", ["Bought", "Unsold"], default=["Bought", "Unsold"])
    sl_f = c2.multiselect("Slot", sorted(auc["slot"].dropna().unique()), placeholder="All slots")
    os_f = c3.selectbox("Origin", ["All", "Indian", "Overseas"])
    ev_f = c4.multiselect("Evidence tier", sorted(auc["evidence_tier"].dropna().unique()), placeholder="All tiers")

    sub = auc[auc["status"].isin(st_f)].copy()
    if sl_f:
        sub = sub[sub["slot"].isin(sl_f)]
    if os_f == "Indian":
        sub = sub[sub["is_overseas"] == 0]
    elif os_f == "Overseas":
        sub = sub[sub["is_overseas"] == 1]
    if ev_f:
        sub = sub[sub["evidence_tier"].isin(ev_f)]

    sub["Fair (₹ Cr)"] = (sub["fair_value_lakh"] / 100.0).round(2)
    sub["Price (₹ Cr)"] = (sub["ref_price_lakh"] / 100.0).round(2)
    sub["Surplus (₹ Cr)"] = (sub["surplus_lakh"] / 100.0).round(2)
    sub["Origin"] = np.where(sub["is_overseas"] == 1, "Overseas", "Indian")

    if len(sub):
        lim = max(float(sub["Fair (₹ Cr)"].max()), float(sub["Price (₹ Cr)"].max()), 6.0) * 1.05
        diag = pd.DataFrame({"x": [0.0, lim], "y": [0.0, lim]})
        line = alt.Chart(diag).mark_line(strokeDash=[5, 4], color="#898781").encode(x="x:Q", y="y:Q")
        pts = alt.Chart(sub).mark_circle(opacity=0.88, stroke="#f0efec", strokeWidth=0.6).encode(
            x=alt.X("Fair (₹ Cr):Q", title="Model fair auction value (₹ Cr)"),
            y=alt.Y("Price (₹ Cr):Q", title="Actual paid / reserve (₹ Cr)"),
            size=alt.Size("involvement_balls:Q", title="Season balls", scale=alt.Scale(range=[45, 340])),
            color=alt.Color("Surplus (₹ Cr):Q", scale=alt.Scale(scheme="redyellowgreen", domainMid=0)),
            tooltip=["name", "team", "status", "slot", "Origin", "war_p50", "war_ce", "Fair (₹ Cr)", "Price (₹ Cr)", "Surplus (₹ Cr)", "evidence_tier"],
        )
        st.altair_chart((line + pts).properties(height=390), width="stretch")
        st.caption("Points below the dashed line represent positive surplus (bargains); points above represent market premiums. Bubble size = expected seasonal ball involvement.")

    show_cols = ["name", "team", "status", "slot", "Origin", "involvement_balls", "war_p50", "war_p10", "war_p90", "war_ce", "Fair (₹ Cr)", "Price (₹ Cr)", "Surplus (₹ Cr)", "evidence_tier"]
    disp_auc = sub[show_cols].sort_values("Surplus (₹ Cr)", ascending=False).rename(columns={
        "name": "Player", "team": "Team", "status": "Status", "slot": "Slot",
        "involvement_balls": "Balls", "war_p50": "WAR", "war_p10": "P10", "war_p90": "P90",
        "war_ce": "Risk-adj WAR", "evidence_tier": "Evidence",
    })
    st.dataframe(disp_auc, hide_index=True, width="stretch")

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
            ("Weston Cheap Substitutes (≥80% WAR at ≤50% Cost)", "High-value reallocation pairs.", alts[alts["alt_name"] != "None"][["target", "slot", "target_cost_cr", "alt_name", "alt_cost_cr", "war_retained_pct", "purse_freed_cr"]].head(10)),
            ("Walk-Away Bid Ceilings", "Maximum rational bid before opportunity cost turns negative.", ceil[["team", "target", "slot", "verdict"]].assign(Paid_Cr=(ceil["actual_paid_lakh"] / 100).round(2), Ceiling_Cr=(ceil["max_bid_ceiling_lakh"] / 100).round(2)).head(10)),
        ],
        footnote="Dan Weston Auction Methodology · Match Involvement × Archetype WAR · Jagadish Alavala",
    )
    st.download_button(
        "Download 1-Page GM Auction Brief (Printable HTML)",
        brief_html.encode("utf-8"),
        file_name="gm_auction_brief.html",
        mime="text/html",
        icon=":material/print:",
    )

with t2:
    st.subheader("8-year archetype scarcity curves (2020–2027, ₹120 Cr basis)")
    sc_plot = scar.copy()
    sc_plot["Median (₹ Cr)"] = (sc_plot["median_equiv_120cr_lakh"] / 100.0).round(2)
    sc_plot["P75 (₹ Cr)"] = (sc_plot["p75_equiv_120cr_lakh"] / 100.0).round(2)
    sc_plot["P90 (₹ Cr)"] = (sc_plot["p90_equiv_120cr_lakh"] / 100.0).round(2)
    bar_p90 = alt.Chart(sc_plot).mark_bar(opacity=0.30).encode(
        y=alt.Y("archetype:N", sort="-x", title=None),
        x=alt.X("P90 (₹ Cr):Q", title="Normalized auction price (₹ Cr on ₹120 Cr purse)"),
        color=alt.Color("origin:N", scale=alt.Scale(domain=["Indian", "Overseas"], range=[BLUE, ORANGE]), title="Origin"),
        tooltip=["archetype", "sales_count", "Median (₹ Cr)", "P75 (₹ Cr)", "P90 (₹ Cr)", "share_above_5cr"],
    )
    bar_p75 = alt.Chart(sc_plot).mark_bar(opacity=0.60).encode(
        y=alt.Y("archetype:N", sort="-x"), x="P75 (₹ Cr):Q",
        color=alt.Color("origin:N", scale=alt.Scale(domain=["Indian", "Overseas"], range=[BLUE, ORANGE]), legend=None),
    )
    dot_med = alt.Chart(sc_plot).mark_point(filled=True, size=85, color="#f0efec").encode(
        y=alt.Y("archetype:N", sort="-x"), x="Median (₹ Cr):Q",
    )
    st.altair_chart((bar_p90 + bar_p75 + dot_med).properties(height=320), width="stretch")

    st.subheader("Chronological walk-forward market pricing backtest (zero leakage)")
    bt_disp = bt.copy()
    bt_disp["Model MAE (₹ Cr)"] = (bt_disp["model_mae_lakh"] / 100.0).round(2)
    bt_disp["Naive MAE (₹ Cr)"] = (bt_disp["naive_median_mae_lakh"] / 100.0).round(2)
    bt_disp["70% Band Cov (%)"] = (bt_disp["band_70_coverage"] * 100.0).round(1)
    st.dataframe(
        bt_disp[["test_year", "train_sales", "test_sales", "Model MAE (₹ Cr)", "Naive MAE (₹ Cr)", "spearman_r", "70% Band Cov (%)"]].rename(columns={
            "test_year": "Test year", "train_sales": "Train sales", "test_sales": "Test sales", "spearman_r": "Spearman r",
        }),
        hide_index=True, width="stretch",
    )

with t3:
    st.subheader("Weston 'almost-as-good' cheap substitutes (≥80% WAR at ≤50% cost)")
    al_valid = alts[alts["alt_name"] != "None"].copy()
    if len(al_valid):
        al_valid["Pair"] = al_valid["target"] + " → " + al_valid["alt_name"]
        ch_a = alt.Chart(al_valid).mark_bar(color=GOOD, opacity=0.85).encode(
            y=alt.Y("Pair:N", sort="-x", title=None),
            x=alt.X("purse_freed_cr:Q", title="Purse freed (₹ Cr)"),
            tooltip=["target", "target_team", "target_cost_cr", "alt_name", "alt_cost_cr", "war_retained_pct", "purse_freed_cr", "match_tier"],
        ).properties(height=280)
        st.altair_chart(ch_a, width="stretch")
    st.dataframe(
        alts[["target", "target_team", "slot", "target_cost_cr", "target_war", "alt_name", "alt_cost_cr", "alt_war", "war_retained_pct", "purse_freed_cr", "match_tier"]],
        hide_index=True, width="stretch",
    )

    st.subheader("Franchise walk-away bid ceilings (risk-adjusted opportunity cost)")
    c_disp = ceil.copy()
    c_disp["Paid (₹ Cr)"] = (c_disp["actual_paid_lakh"] / 100.0).round(2)
    c_disp["Ceiling (₹ Cr)"] = (c_disp["max_bid_ceiling_lakh"] / 100.0).round(2)
    c_disp["Gap (₹ Cr)"] = (c_disp["overpay_vs_ceiling_lakh"] / 100.0).round(2)
    c_disp["Reallocation (B + C)"] = c_disp["backup_b"].astype(str) + " + " + c_disp["upgrade_c"].astype(str)
    st.dataframe(
        c_disp[["team", "target", "slot", "Paid (₹ Cr)", "Ceiling (₹ Cr)", "Gap (₹ Cr)", "Reallocation (B + C)", "verdict"]],
        hide_index=True, width="stretch",
    )

with t4:
    st.subheader("300-run paired Monte Carlo auction simulator (SRH ₹40.15 Cr purse vs 9 rivals)")
    d_plot = draws.copy()
    d_plot["Strategy"] = d_plot["strategy"].str.replace("_", " ")
    box = alt.Chart(d_plot).mark_boxplot(extent="min-max", size=46).encode(
        x=alt.X("Strategy:N", title=None),
        y=alt.Y("squad_war:Q", scale=alt.Scale(zero=False), title="Total projected squad WAR"),
        color=alt.Color("Strategy:N", scale=alt.Scale(range=[BAD, BLUE, GOOD]), legend=None),
    ).properties(height=340)
    st.altair_chart(box, width="stretch")

    st.dataframe(
        sim[["strategy", "mean_squad_war", "p10_squad_war", "p90_squad_war", "mean_spent_cr", "mean_closing_cr", "mean_war_per_10cr", "top3_prob_pct", "purse_trap_pct"]].rename(columns={
            "strategy": "Strategy", "mean_squad_war": "Mean WAR", "p10_squad_war": "P10 WAR",
            "p90_squad_war": "P90 WAR", "mean_spent_cr": "Spent (₹ Cr)", "mean_closing_cr": "Closing (₹ Cr)",
            "mean_war_per_10cr": "WAR / ₹10 Cr", "top3_prob_pct": "Top-3 %", "purse_trap_pct": "Purse trap %",
        }),
        hide_index=True, width="stretch",
    )
    st.caption("Honest caveats: retention prices for Core players are not itemized in the public tracker; leadership, injury status, and brand value are outside the model; rivals do not dynamically counter-adapt in the unilateral simulation.")

footer()
