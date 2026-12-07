import altair as alt
import pandas as pd
import streamlit as st
from lib import data, footer, header

header("Compare players", "Career totals, recent 3-year form, and season-by-season value for up to five players.",
       eyebrow="Squad and auction")

c = st.columns([1.4, 1, 2.6])
role = c[0].radio("Role", ["Batting", "Bowling", "All-round"], horizontal=True)

if role == "All-round":
    bat = data("batting_seasons.csv")
    bowl = data("bowling_seasons.csv")
    df = bat.merge(bowl, on=["league", "year", "player"], how="outer", suffixes=("_bat", "_bowl"))
    for col in ["balls_bat", "runs_bat", "raa_bat", "waa_bat", "impact_bat", "wpa_bat",
                "balls_bowl", "runs_bowl", "raa_bowl", "waa_bowl", "impact_bowl", "wpa_bowl"]:
        df[col] = df[col].fillna(0.0)
    df["balls"] = df["balls_bat"] + df["balls_bowl"]
    df["runs"] = df["runs_bat"]
    df["raa"] = df["raa_bat"] + df["raa_bowl"]
    df["waa"] = df["waa_bat"] + df["waa_bowl"]
    df["impact"] = df["impact_bat"] + df["impact_bowl"]
    df["wpa"] = df["wpa_bat"] + df["wpa_bowl"]
    df = df[(df.balls_bat > 0) & (df.balls_bowl > 0)]
else:
    df = data("batting_seasons.csv" if role == "Batting" else "bowling_seasons.csv")

leagues = ["All"] + sorted(df.league.unique())
lg = c[1].selectbox("League", leagues, index=leagues.index("IPL") if "IPL" in leagues else 0)
if lg != "All":
    df = df[df.league == lg]

pool = df.groupby("player").balls.sum().sort_values(ascending=False)
names = list(pool.index)
defaults_map = {
    "Batting": ["Virat Kohli", "Shreyas Iyer", "Suryakumar Yadav"],
    "Bowling": ["Jasprit Bumrah", "Sunil Narine", "Rashid Khan"],
    "All-round": ["Hardik Pandya", "Sunil Narine", "Andre Russell", "Ravindra Jadeja"],
}
default = [n for n in defaults_map[role] if n in names]
pick = c[2].multiselect("Players (up to 5)", names, default=default, max_selections=5)

if pick:
    d = df[df.player.isin(pick)]
    max_yr = int(d.year.max())
    recent_cut = max_yr - 2
    rec = d[d.year >= recent_cut].groupby("player").agg(
        rec_wpa=("wpa", "sum"), rec_raa=("raa", "sum"), rec_balls=("balls", "sum")
    )
    car = d.groupby("player").agg(
        seasons=("year", "nunique"), balls=("balls", "sum"), runs=("runs", "sum"),
        raa=("raa", "sum"), waa=("waa", "sum"), impact=("impact", "sum"), wpa=("wpa", "sum"),
    )
    car["RAA/100"] = 100 * car.raa / car.balls
    car["WPA/100"] = 100 * car.wpa / car.balls
    car[f"WPA ({recent_cut}–{max_yr})"] = rec["rec_wpa"]
    car[f"RAA/100 ({recent_cut}–{max_yr})"] = 100 * rec["rec_raa"] / rec["rec_balls"]
    N = st.column_config.NumberColumn
    st.dataframe(car.sort_values("wpa", ascending=False), width="stretch", column_config={
        "seasons": N("Seasons"), "balls": N("Balls"), "runs": N("Runs" if role != "Bowling" else "Runs conceded"),
        "raa": N("RAA", format="%+.1f"), "waa": N("WAA", format="%+.1f"), "impact": N("Impact", format="%+.1f"),
        "wpa": N("WPA", format="%+.2f"), "RAA/100": N(format="%+.2f"), "WPA/100": N(format="%+.3f"),
        f"WPA ({recent_cut}–{max_yr})": N(format="%+.2f"), f"RAA/100 ({recent_cut}–{max_yr})": N(format="%+.2f"),
    })
    names_ = {"wpa": "WPA", "raa": "RAA", "raa_100": "RAA per 100 balls", "impact": "Impact"}
    metric = st.radio("Season metric", list(names_), format_func=names_.get, horizontal=True)
    s = d.groupby(["player", "year"], as_index=False)[["wpa", "raa", "impact", "balls"]].sum()
    s["raa_100"] = (100 * s.raa / s.balls).round(1)
    st.altair_chart(alt.Chart(s).mark_line(point=alt.OverlayMarkDef(size=60, filled=True), strokeWidth=2).encode(
        x=alt.X("year:O", title="Season"), y=alt.Y(f"{metric}:Q", title=names_[metric]),
        color=alt.Color("player:N", title=None, sort=pick, legend=alt.Legend(orient="top")),
        tooltip=["player", "year", alt.Tooltip(f"{metric}:Q", format="+.2f"), "balls"]).properties(height=360),
        width="stretch")
else:
    st.caption("Pick at least one player.")
footer()
