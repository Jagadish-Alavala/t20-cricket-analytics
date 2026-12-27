import altair as alt
import pandas as pd
import streamlit as st
from lib import data, footer, header

header("Compare players", "Recorded totals, recent 3-year form, and season-by-season value for up to five players.",
       eyebrow="Squad and auction")

c = st.columns([1.4, 1, 2.6])
role = c[0].radio("Role", ["Batting", "Bowling", "All-round"], horizontal=True)

if role == "All-round":
    bat = data("batting_seasons.csv")
    bowl = data("bowling_seasons.csv")
    df = bat.merge(bowl, on=["league", "year", "player_key"], how="outer", validate="one_to_one", suffixes=("_bat", "_bowl"))
    df["player"] = df.player_bat.fillna(df.player_bowl)
    for col in ["balls_bat", "runs_bat", "raa_bat", "waa_bat", "impact_bat", "wpa_bat",
                "balls_bowl", "runs_bowl", "raa_bowl", "waa_bowl", "impact_bowl", "wpa_bowl"]:
        df[col] = df[col].fillna(0.0)
    df["wp_balls"] = df.wp_balls_bat.fillna(0) + df.wp_balls_bowl.fillna(0)
    df["balls"] = df["balls_bat"] + df["balls_bowl"]
    df["runs"] = df["runs_bat"]
    df["raa"] = df["raa_bat"] + df["raa_bowl"]
    df["waa"] = df["waa_bat"] + df["waa_bowl"]
    df["impact"] = df["impact_bat"] + df["impact_bowl"]
    df["wpa"] = df["wpa_bat"] + df["wpa_bowl"]

else:
    df = data("batting_seasons.csv" if role == "Batting" else "bowling_seasons.csv")

leagues = ["All"] + sorted(df.league.unique())
lg = c[1].selectbox("League", leagues, index=leagues.index("IPL") if "IPL" in leagues else 0)
if lg != "All":
    df = df[df.league == lg]

if role == "All-round":
    workload = df.groupby("player_key")[["balls_bat","balls_bowl"]].sum()
    df = df[df.player_key.isin(workload[(workload > 0).all(axis=1)].index)]
st.caption("Available seasons in this archive. Rates use non-wide attempts. All-round totals include single-discipline seasons.")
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
    max_yr = int(df.year.max())
    recent_cut = max_yr - 2
    rec = d[d.year >= recent_cut].groupby("player").agg(
        rec_wpa=("wpa", "sum"), rec_raa=("raa", "sum"), rec_balls=("balls", "sum")
    )
    car = d.groupby("player").agg(
        seasons=("year", "nunique"), wp_balls=("wp_balls","sum"), balls=("balls", "sum"), runs=("runs", "sum"),
        raa=("raa", "sum"), waa=("waa", "sum"), impact=("impact", "sum"), wpa=("wpa", "sum"),
    )
    car["RAA/100"] = 100 * car.raa / car.balls.replace(0,float("nan"))
    car["WPA/100"] = 100 * car.wpa / car.wp_balls.replace(0,float("nan"))
    car[f"WPA ({recent_cut}–{max_yr})"] = rec["rec_wpa"]
    car[f"RAA/100 ({recent_cut}–{max_yr})"] = 100 * rec["rec_raa"] / rec["rec_balls"].replace(0,float("nan"))
    N = st.column_config.NumberColumn
    st.dataframe(car.sort_values("wpa", ascending=False), width="stretch", column_config={
        "seasons": N("Seasons"), "balls": N("Non-wide attempts"), "runs": N("Batting runs" if role != "Bowling" else "Runs conceded"),
        "raa": N("RAA", format="%+.1f"), "waa": N("WAA", format="%+.1f"), "impact": N("Impact", format="%+.1f"),
        "wpa": N("WPA", format="%+.2f"), "RAA/100": N(format="%+.2f"), "WPA/100": N(format="%+.3f"),
        f"WPA ({recent_cut}–{max_yr})": N(format="%+.2f"), f"RAA/100 ({recent_cut}–{max_yr})": N(format="%+.2f"),
    })
    names_ = {"wpa": "WPA", "raa": "RAA", "raa_100": "RAA per 100 balls", "impact": "Impact"}
    metric = st.radio("Season metric", list(names_), format_func=names_.get, horizontal=True)
    s = d.groupby(["player", "year"], as_index=False)[["wpa", "raa", "impact", "balls"]].sum()
    s["raa_100"] = (100 * s.raa / s.balls.replace(0,float("nan"))).round(1)
    st.altair_chart(alt.Chart(s).mark_line(point=alt.OverlayMarkDef(size=60, filled=True), strokeWidth=2).encode(
        x=alt.X("year:O", title="Season"), y=alt.Y(f"{metric}:Q", title=names_[metric]),
        color=alt.Color("player:N", title=None, sort=pick, legend=alt.Legend(orient="top")),
        tooltip=["player", "year", alt.Tooltip(f"{metric}:Q", format="+.2f"), "balls"]).properties(height=360),
        width="stretch")
else:
    st.caption("Pick at least one player.")
footer()
