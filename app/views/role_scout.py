import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from lib import BLUE, ORANGE, balls, footer, header, tiles
from matchup_profile import death_hitting_gate

BAT_ROLES = {
    "All phases": ["PP", "Mid1", "Mid2", "Slog"],
    "Powerplay enforcer (overs 1–6)": ["PP"],
    "Middle-overs batter (overs 7–16)": ["Mid1", "Mid2"],
    "Death finisher (overs 17–20)": ["Slog"],
}
BOWL_ROLES = {
    "All phases": ["PP", "Mid1", "Mid2", "Slog"],
    "Powerplay new-ball (overs 1–6)": ["PP"],
    "Middle-overs controller / wicket-taker (overs 7–16)": ["Mid1", "Mid2"],
    "Death specialist (overs 17–20)": ["Slog"],
}

header(
    "Role and replacement scout",
    "Find phase specialists and statistical replacements across all available competitions (IPL, SMAT, BBL, Blast, CPL, ILT20, MLC…).",
    eyebrow="Squad and auction",
)

d = balls()
if d is None:
    st.info("This page needs the ball-by-ball table. Build it with `python metrics/ball_tags.py`, then reload.")
    st.stop()

y0, y1 = int(d.year.min()), int(d.year.max())

c1, c2, c3, c4 = st.columns([1.1, 1.8, 1.5, 1.5])
side = c1.radio("Discipline", ["Batting", "Bowling"], horizontal=True)
role_map = BAT_ROLES if side == "Batting" else BOWL_ROLES
role = c2.selectbox("Role / phase", list(role_map))
lg = c3.multiselect("Leagues", sorted(d.league.cat.categories), placeholder="All available competitions")
yrs = c4.slider("Seasons", y0, y1, (max(y0, y1 - 2), y1))

f1, f2, f3 = st.columns([1.2, 1.4, 1.4])
min_b = f1.slider("Min balls in role", 40, 400, 80, 20)
if side == "Batting":
    hand_f = f2.multiselect("Batting hand", ["Right", "Left"], default=["Right", "Left"])
    vs_kind = f3.multiselect("Facing bowler type", ["pace", "spin"], default=["pace", "spin"])
else:
    style_f = f2.multiselect("Bowling style", ["Pace", "OB", "LB", "SLA", "LWS"], default=["Pace", "OB", "LB", "SLA", "LWS"])
    vs_hand = f3.multiselect("Against batter hand", ["Right", "Left"], default=["Right", "Left"])

phases = role_map[role]
mask = d.year.between(*yrs) & d.phase.isin(phases) & (d.league.isin(lg) if lg else True)

if side == "Batting":
    mask &= (d.wide == 0)
    if hand_f and len(hand_f) < 2:
        mask &= d.bat_hand.isin(hand_f)
    if vs_kind and len(vs_kind) < 2:
        mask &= d.kind.isin(vs_kind)
    sub = d.loc[mask, ["batter", "league", "kind", "bat_runs", "out", "raa", "waa", "impact", "wpa"]].copy()
    if sub.empty:
        st.warning("No balls match these filters.")
        st.stop()
    sub["bat_runs"] = sub["bat_runs"].astype("int64")

    g = sub.groupby("batter", observed=True).agg(
        Balls=("bat_runs", "size"),
        Runs=("bat_runs", "sum"),
        Outs=("out", "sum"),
        Dots=("bat_runs", lambda s: int((s == 0).sum())),
        Bnds=("bat_runs", lambda s: int(s.isin([4, 6]).sum())),
        RAA=("raa", "sum"),
        WPA=("wpa", "sum"),
        Impact=("impact", "sum"),
        Leagues=("league", lambda s: ", ".join(sorted(s.dropna().astype(str).unique()))),
    )
    g = g[g.Balls >= min_b].copy()
    if g.empty:
        st.info(f"No batters with {min_b}+ balls in this role under current filters. Lower Min balls.")
        st.stop()

    # Pace/Spin RAA/100 splits
    ps = sub.groupby(["batter", "kind"], observed=True).agg(b=("bat_runs", "size"), raa=("raa", "sum"))
    ps["r100"] = 100 * ps.raa / ps.b
    piv = ps["r100"].unstack()
    g["SR"] = 100 * g.Runs / g.Balls
    g["Avg"] = g.Runs / g.Outs.replace(0, np.nan)
    g["Boundary %"] = 100 * g.Bnds / g.Balls
    g["Dot %"] = 100 * g.Dots / g.Balls
    g["Balls/dis"] = g.Balls / g.Outs.replace(0, np.nan)
    g["RAA/100"] = 100 * g.RAA / g.Balls
    g["WPA/100"] = 100 * g.WPA / g.Balls
    g["Impact/100"] = 100 * g.Impact / g.Balls
    g["vs Pace RAA/100"] = piv.get("pace", np.nan)
    g["vs Spin RAA/100"] = piv.get("spin", np.nan)
    g["Death Gate"] = [death_hitting_gate(sr, av, int(b)) for sr, av, b in zip(g["SR"], g["Avg"], g["Balls"])]
    g = g.reset_index().rename(columns={"batter": "Player"})

    sort_col = st.radio("Rank by", ["RAA/100", "WPA/100", "Impact/100", "SR"], horizontal=True)
    ranked = g.sort_values(sort_col, ascending=False).reset_index(drop=True)
    ranked.index += 1

    top = ranked.iloc[0]
    tiles([
        ("Pool size", f"{len(ranked):,}", f"batters with {min_b}+ balls", None, None),
        (f"Top by {sort_col}", top.Player, f"{top['RAA/100']:+.1f} RAA/100 · SR {top.SR:.1f}", None, None),
        ("Pool median SR", f"{ranked.SR.median():.1f}", f"Boundary {ranked['Boundary %'].median():.1f}%", None, None),
    ], min_w=170)

    N = st.column_config.NumberColumn
    cols = ["Player", "Leagues", "Balls", "Runs", "Avg", "SR", "Boundary %", "Dot %", "RAA/100", "WPA/100", "Impact/100", "vs Pace RAA/100", "vs Spin RAA/100", "Death Gate"]
    st.dataframe(
        ranked[cols], width="stretch", height=430,
        column_config={
            "Avg": N(format="%.1f"), "SR": N(format="%.1f"), "Boundary %": N(format="%.1f"), "Dot %": N(format="%.1f"),
            "RAA/100": N(format="%+.1f"), "WPA/100": N(format="%+.2f"),
            "Impact/100": N(format="%+.1f"), "vs Pace RAA/100": N(format="%+.1f"), "vs Spin RAA/100": N(format="%+.1f"),
        },
    )
    st.caption("**Dual-Threshold Death Gate:** True Death Finisher requires `SR ≥ 180 AND Avg ≥ 25`; `SR ≥ 175` with `Avg < 20` is flagged as a *Hollow High-SR Trap*.")

    st.markdown("**Role profile: Strike rate vs RAA per 100 balls**")
    pts = ranked.head(200)
    base = alt.Chart(pts).encode(x=alt.X("SR:Q", title="Strike rate", scale=alt.Scale(zero=False)), y=alt.Y("RAA/100:Q", title="RAA per 100 balls"))
    dots = base.mark_circle(color=BLUE, opacity=0.75).encode(
        size=alt.Size("Balls:Q", legend=None, scale=alt.Scale(range=[40, 260])),
        tooltip=["Player", "Leagues", "Balls", alt.Tooltip("SR:Q", format=".1f"), alt.Tooltip("RAA/100:Q", format="+.1f"), alt.Tooltip("WPA/100:Q", format="+.2f")],
    )
    lbl = base.transform_filter(alt.datum["RAA/100"] >= float(pts["RAA/100"].nlargest(10).min())).mark_text(
        dy=-10, fontSize=11, color="#334155"
    ).encode(text="Player:N")
    st.altair_chart((dots + lbl).properties(height=360).interactive(), width="stretch")

    # Replacement similarity finder
    st.markdown("#### Find a statistical replacement")
    st.caption("Similarity is 100 / (1 + standardized distance). Higher scores indicate closer historical profiles. Future performance is uncertain.")
    feat_cols = ["SR", "Boundary %", "Dot %", "RAA/100", "WPA/100"]
    sim_df = ranked.dropna(subset=feat_cols).set_index("Player")
    if len(sim_df) >= 5:
        target = st.selectbox("Benchmark player to replace / mirror", sim_df.index.tolist())
        X = sim_df[feat_cols].astype(float)
        Z = (X - X.mean()) / X.std().replace(0, 1.0)
        dist = np.sqrt(((Z - Z.loc[target]) ** 2).sum(axis=1))
        sim_score = (100 / (1 + dist)).round(1)
        out_sim = sim_df.assign(**{"Similarity": sim_score}).drop(index=target).sort_values("Similarity", ascending=False).head(10).reset_index()
        st.dataframe(
            out_sim[["Player", "Similarity", "Leagues", "Balls", "SR", "Boundary %", "Dot %", "RAA/100", "WPA/100"]],
            hide_index=True, width="stretch",
            column_config={"Similarity": N(format="%.1f"), "SR": N(format="%.1f"), "Boundary %": N(format="%.1f"),
                           "Dot %": N(format="%.1f"), "RAA/100": N(format="%+.1f"), "WPA/100": N(format="%+.2f")},
        )

else:
    if style_f and len(style_f) < 5:
        mask &= d["style"].isin(style_f)
    if vs_hand and len(vs_hand) < 2:
        mask &= d.bat_hand.isin(vs_hand)
    sub = d.loc[mask, ["bowler", "league", "style", "bat_hand", "bat_runs", "conceded", "wide", "legal", "bowler_wkt", "b_raa", "b_wpa", "b_impact"]].copy()
    if sub.empty:
        st.warning("No balls match these filters.")
        st.stop()
    for col in ("bat_runs", "conceded", "wide", "legal"):
        sub[col] = sub[col].astype("int64")

    g = sub.groupby("bowler", observed=True).agg(
        Legal=("legal", "sum"),
        NW_balls=("wide", lambda s: int((s == 0).sum())),
        Runs=("conceded", "sum"),
        Wkts=("bowler_wkt", "sum"),
        Dots=("conceded", lambda s: 0),
        RAA=("b_raa", lambda s: 0.0),
        WPA=("b_wpa", lambda s: 0.0),
        Impact=("b_impact", lambda s: 0.0),
        Style=("style", lambda s: s.dropna().mode().iloc[0] if len(s.dropna()) else "–"),
        Leagues=("league", lambda s: ", ".join(sorted(s.dropna().astype(str).unique()))),
    )
    # Exact legal dots & boundary % and non-wide metric sums
    lb = sub[sub.legal == 1]
    dot_s = lb.assign(d=(lb.conceded == 0).astype(int), bnd=lb.bat_runs.isin([4, 6]).astype(int)).groupby("bowler", observed=True).agg(dots=("d", "sum"), bnds=("bnd", "sum"))
    nw = sub[sub.wide == 0].groupby("bowler", observed=True).agg(raa=("b_raa", "sum"), wpa=("b_wpa", "sum"), imp=("b_impact", "sum"))
    g["Dots"] = dot_s["dots"].reindex(g.index).fillna(0)
    g["Bnds"] = dot_s["bnds"].reindex(g.index).fillna(0)
    g["RAA"] = nw["raa"].reindex(g.index).fillna(0.0)
    g["WPA"] = nw["wpa"].reindex(g.index).fillna(0.0)
    g["Impact"] = nw["imp"].reindex(g.index).fillna(0.0)

    g = g[g.Legal >= min_b].copy()
    if g.empty:
        st.info(f"No bowlers with {min_b}+ balls in this role under current filters. Lower Min balls.")
        st.stop()

    g["Econ"] = 6 * g.Runs / g.Legal
    g["Dot %"] = 100 * g.Dots / g.Legal
    g["Boundary %"] = 100 * g.Bnds / g.Legal
    g["Balls/wkt"] = g.Legal / g.Wkts.replace(0, np.nan)
    g["RAA saved/100"] = 100 * g.RAA / g.NW_balls.clip(lower=1)
    g["WPA/100"] = 100 * g.WPA / g.NW_balls.clip(lower=1)
    g["Impact/100"] = 100 * g.Impact / g.NW_balls.clip(lower=1)

    rh = sub[sub.bat_hand == "Right"].groupby("bowler", observed=True).agg(r=("conceded", "sum"), l=("legal", "sum"))
    lh = sub[sub.bat_hand == "Left"].groupby("bowler", observed=True).agg(r=("conceded", "sum"), l=("legal", "sum"))
    g["vs RHB Econ"] = (6 * rh.r / rh.l.replace(0, np.nan)).reindex(g.index)
    g["vs LHB Econ"] = (6 * lh.r / lh.l.replace(0, np.nan)).reindex(g.index)
    g["IPL Readiness"] = np.where(
        (g["Econ"] > 10.0) & (~g["Leagues"].str.contains("IPL", na=False)),
        "Caution (>10 RPO non-IPL — part-timer risk)",
        np.where(g["Econ"] <= 8.0, "High control (≤8.0)", "Standard"),
    )
    g = g.reset_index().rename(columns={"bowler": "Player"})

    sort_col = st.radio("Rank by", ["RAA saved/100", "WPA/100", "Impact/100", "Econ"], horizontal=True)
    ranked = g.sort_values(sort_col, ascending=(sort_col == "Econ")).reset_index(drop=True)
    ranked.index += 1

    top = ranked.iloc[0]
    tiles([
        ("Pool size", f"{len(ranked):,}", f"bowlers with {min_b}+ balls", None, None),
        (f"Top by {sort_col}", top.Player, f"{top['RAA saved/100']:+.1f} RAA saved/100 · Econ {top.Econ:.2f}", None, None),
        ("Pool median Econ", f"{ranked.Econ.median():.2f}", f"Dot {ranked['Dot %'].median():.1f}%", None, None),
    ], min_w=170)

    N = st.column_config.NumberColumn
    cols = ["Player", "Style", "Leagues", "Legal", "Wkts", "Econ", "Dot %", "Boundary %", "Balls/wkt", "RAA saved/100", "WPA/100", "Impact/100", "vs RHB Econ", "vs LHB Econ", "IPL Readiness"]
    st.dataframe(
        ranked[cols], width="stretch", height=430,
        column_config={
            "Legal": N("Balls"), "Econ": N(format="%.2f"), "Dot %": N(format="%.1f"),
            "Boundary %": N(format="%.1f"), "Balls/wkt": N(format="%.1f"),
            "RAA saved/100": N(format="%+.1f"), "WPA/100": N(format="%+.2f"),
            "Impact/100": N(format="%+.1f"), "vs RHB Econ": N(format="%.2f"), "vs LHB Econ": N(format="%.2f"),
        },
    )

    st.markdown("**Role profile: Economy vs RAA saved per 100 balls**")
    pts = ranked.head(200)
    base = alt.Chart(pts).encode(
        x=alt.X("Econ:Q", title="Economy (lower is better)", scale=alt.Scale(zero=False)),
        y=alt.Y("RAA saved/100:Q", title="RAA saved per 100 balls"),
    )
    dots = base.mark_circle(color=ORANGE, opacity=0.75).encode(
        size=alt.Size("Legal:Q", legend=None, scale=alt.Scale(range=[40, 260])),
        tooltip=["Player", "Style", "Leagues", "Legal", alt.Tooltip("Econ:Q", format=".2f"), alt.Tooltip("RAA saved/100:Q", format="+.1f")],
    )
    lbl = base.transform_filter(alt.datum["RAA saved/100"] >= float(pts["RAA saved/100"].nlargest(10).min())).mark_text(
        dy=-10, fontSize=11, color="#334155"
    ).encode(text="Player:N")
    st.altair_chart((dots + lbl).properties(height=360).interactive(), width="stretch")

    st.markdown("#### Find a statistical replacement")
    st.caption("Similarity is 100 / (1 + standardized distance). Higher scores indicate closer historical profiles. Future performance is uncertain.")
    feat_cols = ["Econ", "Dot %", "Boundary %", "RAA saved/100", "WPA/100"]
    sim_df = ranked.dropna(subset=feat_cols).set_index("Player")
    if len(sim_df) >= 5:
        target = st.selectbox("Benchmark bowler to replace / mirror", sim_df.index.tolist())
        X = sim_df[feat_cols].astype(float)
        Z = (X - X.mean()) / X.std().replace(0, 1.0)
        dist = np.sqrt(((Z - Z.loc[target]) ** 2).sum(axis=1))
        sim_score = (100 / (1 + dist)).round(1)
        out_sim = sim_df.assign(**{"Similarity": sim_score}).drop(index=target).sort_values("Similarity", ascending=False).head(10).reset_index()
        st.dataframe(
            out_sim[["Player", "Similarity", "Style", "Leagues", "Legal", "Econ", "Dot %", "RAA saved/100", "WPA/100"]],
            hide_index=True, width="stretch",
            column_config={"Similarity": N(format="%.1f"), "Legal": N("Balls"), "Econ": N(format="%.2f"),
                           "Dot %": N(format="%.1f"), "RAA saved/100": N(format="%+.1f"), "WPA/100": N(format="%+.2f")},
        )

footer()
