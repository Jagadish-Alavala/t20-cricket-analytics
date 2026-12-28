import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from lib import (
    BLUE, ORANGE, balls, footer, header, is_local, local_match_dates,
    illegal_boundary_runs, non_boundary_econ, non_boundary_sr, tiles,
)

header(
    "Form guide",
    "Compare each player's last N innings (or recent days) against their prior baseline to spot hot streaks, slumps, and why they changed.",
    eyebrow="Local workbench · Form",
)

if not is_local():
    st.info("This view is enabled only in the local app.")
    st.stop()

d = balls()
if d is None:
    st.info("Ball-by-ball table missing.")
    st.stop()

dates = local_match_dates()
if not dates:
    st.warning("Match dates require the local SQLite database (`CRICKET_DB`).")
    st.stop()

c1, c2, c3, c4 = st.columns([1.1, 1.5, 1.5, 1.2])
side = c1.radio("Discipline", ["Batting", "Bowling"], horizontal=True)
window_mode = c2.selectbox("Recent window", ["Last 10 innings", "Last 5 innings", "Last 20 innings", "Last 90 days", "Last 180 days"])
leagues = sorted(d.league.cat.categories)
lg = c3.multiselect("Leagues", leagues, placeholder="All available competitions")
min_b = c4.slider("Min balls in window", 30, 200, 50, 10)

m_scope = pd.Series(True, index=d.index)
if lg:
    m_scope &= d.league.isin(lg)
if side == "Batting":
    m_scope &= (d.wide == 0)
who_col = "batter" if side == "Batting" else "bowler"

cols = [
    "match_id", "year", who_col, "bat_runs", "conceded", "wide", "legal",
    "out" if side == "Batting" else "bowler_wkt",
    "raa" if side == "Batting" else "b_raa",
    "wpa" if side == "Batting" else "b_wpa",
]
sub = d.loc[m_scope, cols].copy()
for col in ("bat_runs", "conceded", "wide", "legal"):
    sub[col] = sub[col].astype("int64")
sub["match_date"] = sub["match_id"].astype(str).map(dates)
sub = sub[sub["match_date"].notna()].copy()
if sub.empty:
    st.warning("No dated matches match these filters.")
    st.stop()

max_dt = pd.to_datetime(sub["match_date"].max())
last_seen = sub.groupby(who_col, observed=True)["match_date"].max()
if st.checkbox("Active within 365 days of the latest selected match", value=True):
    active = last_seen[pd.to_datetime(last_seen) >= max_dt - pd.Timedelta(days=365)]
    sub = sub[sub[who_col].isin(active.index)]
st.caption("Changes require at least the selected minimum workload in the earlier sample too.")
sub = sub.rename(columns={who_col: "Player"})

# Build match-level index per player sorted newest first
m_dates = sub[["Player", "match_id", "match_date"]].drop_duplicates().sort_values(
    ["Player", "match_date", "match_id"], ascending=[True, False, False]
)
if "innings" in window_mode:
    n_inns = int(window_mode.split()[1])
    m_dates["rk"] = m_dates.groupby("Player", observed=True).cumcount() + 1
    m_dates["is_recent"] = m_dates["rk"] <= n_inns
else:
    days = int(window_mode.split()[1])
    cutoff = (max_dt - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    m_dates["is_recent"] = m_dates["match_date"] >= cutoff

sub = sub.merge(m_dates[["Player", "match_id", "is_recent"]], on=["Player", "match_id"], how="left")

rec = sub[sub["is_recent"]]
base = sub[~sub["is_recent"]]

if side == "Batting":
    def _agg_bat(frame):
        g = frame.groupby("Player", observed=True).agg(
            Inns=("match_id", "nunique"),
            Balls=("bat_runs", "size"),
            Runs=("bat_runs", "sum"),
            Outs=("out", "sum"),
            Dots=("bat_runs", lambda s: int((s == 0).sum())),
            Fours=("bat_runs", lambda s: int((s == 4).sum())),
            Sixes=("bat_runs", lambda s: int((s == 6).sum())),
            RAA=("raa", "sum"),
            WPA=("wpa", "sum"), WP_balls=("wpa","count"),
        )
        g["SR"] = 100.0 * g.Runs / g.Balls.clip(lower=1)
        g["NB SR"] = non_boundary_sr(g.Runs, g.Balls, g.Fours, g.Sixes)
        g["Dot %"] = 100.0 * g.Dots / g.Balls.clip(lower=1)
        g["Bnd %"] = 100.0 * (g.Fours + g.Sixes) / g.Balls.clip(lower=1)
        g["Bp6"] = np.where(g.Sixes > 0, g.Balls / g.Sixes, np.nan)
        g["RAA/100"] = 100.0 * g.RAA / g.Balls.clip(lower=1)
        g["WPA/100"] = 100 * g.WPA / g.WP_balls.replace(0,np.nan)
        return g

    r_df = _agg_bat(rec)
    b_df = _agg_bat(base)
    b_df = b_df[b_df.Balls >= min_b]
    r_df = r_df[r_df.Balls >= min_b].copy()
    merged = r_df.join(b_df[["Balls", "SR", "RAA/100", "Bnd %", "Dot %"]], suffixes=("", " (base)"))
    merged["Δ RAA/100"] = merged["RAA/100"] - merged["RAA/100 (base)"]
    merged["Δ SR"] = merged["SR"] - merged["SR (base)"]
    merged["Δ Bnd %"] = merged["Bnd %"] - merged["Bnd % (base)"]
    merged = merged.sort_values("RAA/100", ascending=False).reset_index()

    if len(merged):
        hot = merged.iloc[0]
        riser = merged.dropna(subset=["Δ RAA/100"]).sort_values("Δ RAA/100", ascending=False)
        riser_row = riser.iloc[0] if len(riser) else hot
        tiles([
            ("In-form #1", hot.Player, f"{hot['RAA/100']:+.1f} RAA/100 · SR {hot.SR:.1f} ({int(hot.Inns)} inns)", None, None),
            ("Biggest improver vs base", riser_row.Player, f"{riser_row['Δ RAA/100']:+.1f} Δ RAA/100 · {riser_row['Δ SR']:+.1f} Δ SR", None, None) if len(riser) else ("Change", "—", "Insufficient prior sample", None, None),
            ("Latest match date", max_dt.strftime("%Y-%m-%d"), f"{len(merged):,} batters with {min_b}+ balls", None, None),
        ], min_w=190)

    N = st.column_config.NumberColumn
    merged["Last played"] = merged.Player.map(last_seen)
    cols_show = ["Player", "Last played", "Inns", "Balls", "Runs", "SR", "NB SR", "Dot %", "Bnd %", "Bp6", "RAA/100", "WPA/100", "RAA/100 (base)", "Δ RAA/100", "Δ SR"]
    st.dataframe(
        merged[cols_show], hide_index=True, width="stretch", height=430,
        column_config={
            "SR": N(format="%.1f"), "NB SR": N("Non-Bnd SR", format="%.1f"), "Dot %": N(format="%.1f"),
            "Bnd %": N(format="%.1f"), "Bp6": N("Balls/6", format="%.1f"),
            "RAA/100": N(format="%+.1f"), "WPA/100": N(format="%+.2f"),
            "RAA/100 (base)": N("Base RAA/100", format="%+.1f"),
            "Δ RAA/100": N(format="%+.1f"), "Δ SR": N(format="%+.1f"),
        },
    )
else:
    def _agg_bowl(frame):
        lb = frame[frame.legal == 1]
        lb_g = lb.groupby("Player", observed=True).agg(
            Dots=("conceded", lambda s: int((s == 0).sum())),
            Fours=("bat_runs", lambda s: int((s == 4).sum())),
            Sixes=("bat_runs", lambda s: int((s == 6).sum())),
        )
        nw = frame[frame.wide == 0].groupby("Player", observed=True).agg(
            NW=("legal", "size"), RAA=("b_raa", "sum"), WPA=("b_wpa", "sum"), WP_balls=("b_wpa","count")
        )
        g = frame.groupby("Player", observed=True).agg(
            Inns=("match_id", "nunique"), Legal=("legal", "sum"), Runs=("conceded", "sum"), Wkts=("bowler_wkt", "sum")
        ).join(lb_g).join(nw)
        g["Econ"] = 6.0 * g.Runs / g.Legal.replace(0, np.nan)
        g["NB Econ"] = non_boundary_econ(g.Runs, g.Legal, g.Fours, g.Sixes, illegal_boundary_runs(frame, "Player").reindex(g.index))
        g["Dot %"] = 100.0 * g.Dots / g.Legal.replace(0, np.nan)
        g["Bnd %"] = 100.0 * (g.Fours + g.Sixes) / g.Legal.replace(0, np.nan)
        g["RAA/100"] = 100.0 * g.RAA / g.NW.clip(lower=1)
        g["WPA/100"] = 100 * g.WPA / g.WP_balls.replace(0,np.nan)
        return g

    r_df = _agg_bowl(rec)
    b_df = _agg_bowl(base)
    b_df = b_df[b_df.Legal >= min_b]
    r_df = r_df[r_df.Legal >= min_b].copy()
    merged = r_df.join(b_df[["Legal", "Econ", "RAA/100"]], suffixes=("", " (base)"))
    merged["Δ RAA/100"] = merged["RAA/100"] - merged["RAA/100 (base)"]
    merged["Δ Econ"] = merged["Econ"] - merged["Econ (base)"]
    merged = merged.sort_values("RAA/100", ascending=False).reset_index()

    if len(merged):
        hot = merged.iloc[0]
        riser = merged.dropna(subset=["Δ RAA/100"]).sort_values("Δ RAA/100", ascending=False)
        riser_row = riser.iloc[0] if len(riser) else hot
        tiles([
            ("In-form #1", hot.Player, f"{hot['RAA/100']:+.1f} RAA saved/100 · Econ {hot.Econ:.2f}", None, None),
            ("Biggest improver vs base", riser_row.Player, f"{riser_row['Δ RAA/100']:+.1f} Δ RAA/100 · {riser_row['Δ Econ']:+.2f} Δ Econ", None, None) if len(riser) else ("Change", "—", "Insufficient prior sample", None, None),
            ("Latest match date", max_dt.strftime("%Y-%m-%d"), f"{len(merged):,} bowlers with {min_b}+ balls", None, None),
        ], min_w=190)

    N = st.column_config.NumberColumn
    merged["Last played"] = merged.Player.map(last_seen)
    cols_show = ["Player", "Last played", "Inns", "Legal", "Wkts", "Econ", "NB Econ", "Dot %", "Bnd %", "RAA/100", "WPA/100", "RAA/100 (base)", "Δ RAA/100", "Δ Econ"]
    st.dataframe(
        merged[cols_show], hide_index=True, width="stretch", height=430,
        column_config={
            "Legal": N("Balls"), "Econ": N(format="%.2f"), "NB Econ": N("Non-Bnd Econ", format="%.2f"),
            "Dot %": N(format="%.1f"), "Bnd %": N(format="%.1f"),
            "RAA/100": N("RAA saved/100", format="%+.1f"), "WPA/100": N(format="%+.2f"),
            "RAA/100 (base)": N("Base RAA/100", format="%+.1f"),
            "Δ RAA/100": N(format="%+.1f"), "Δ Econ": N(format="%+.2f"),
        },
    )

pts = merged.dropna(subset=["RAA/100 (base)", "RAA/100"]).head(200)
if len(pts):
    st.markdown("**Baseline vs Recent Form** (above diagonal = trending better than career/prior baseline)")
    lo = float(min(pts["RAA/100 (base)"].min(), pts["RAA/100"].min()) - 5)
    hi = float(max(pts["RAA/100 (base)"].max(), pts["RAA/100"].max()) + 5)
    diag = alt.Chart(pd.DataFrame({"x": [lo, hi], "y": [lo, hi]})).mark_line(strokeDash=[4, 4], color="#6b7280").encode(x="x:Q", y="y:Q")
    base_ch = alt.Chart(pts).encode(
        x=alt.X("RAA/100 (base):Q", title="Prior baseline RAA/100"),
        y=alt.Y("RAA/100:Q", title="Recent window RAA/100"),
    )
    dots = base_ch.mark_circle(color=BLUE if side == "Batting" else ORANGE, opacity=0.8).encode(
        size=alt.Size("Balls:Q" if side == "Batting" else "Legal:Q", legend=None, scale=alt.Scale(range=[40, 220])),
        tooltip=["Player", alt.Tooltip("RAA/100 (base):Q", format="+.1f"), alt.Tooltip("RAA/100:Q", format="+.1f"), alt.Tooltip("Δ RAA/100:Q", format="+.1f")],
    )
    lbl = base_ch.transform_filter(alt.datum["RAA/100"] >= float(pts["RAA/100"].nlargest(10).min())).mark_text(
        dy=-10, fontSize=11, color="#334155"
    ).encode(text="Player:N")
    st.altair_chart((diag + dots + lbl).properties(height=360).interactive(), width="stretch")

footer()
