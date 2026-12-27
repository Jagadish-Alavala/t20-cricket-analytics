"""Local Stage 3 forecasts and player comparisons."""
import json

import pandas as pd
import streamlit as st
from lib import ROOT, DATA, header, footer

header("Player skill", "Compare players in the same situation and check the predictions against later matches.",
       eyebrow="Research · Stage 3")
folder = ROOT.parent / "stage3_skill"
files = ["model_summary.json", "ratings.csv", "validation.csv", "ranking.csv", "predictions.parquet",
         "by_league.csv", "impact_validation.csv", "paired.csv"]
if not all((folder / name).is_file() for name in files):
    st.info("Run .venv/bin/python -m metrics.player_skill from T20_Analytics_App to build the local forecasts.")
    st.stop()
info = json.loads((folder / "model_summary.json").read_text())
if json.loads((DATA / "summary.json").read_text())["latest_match"] > info["latest"]:
    st.warning("Newer matches are available. Rebuild the skill models to refresh these ratings.")


@st.cache_data(max_entries=2)
def profiles(path, version):
    return pd.read_csv(path)


@st.cache_data(max_entries=10)
def deliveries(path, version, mid):
    return pd.read_parquet(path, filters=[("match_id", "==", mid)])


path = folder / "ratings.csv"
ratings = profiles(path, path.stat().st_mtime_ns)
st.caption(f"Men’s T20 · {info['matches']:,} full-length decided matches through {info['latest']} · "
           f"{info['events']:,} non-wide attempts · {info['test_events']:,} forecasts tested. No-balls count here.")
learn, board, validate = st.tabs(["Work through a ball", "Compare players", "Check the evidence"])

with learn:
    presets = {
        "2024 World Cup final · Bumrah to Jansen": ("0aaa903c-1b4e-4647-b739-bdfa695798f4", 109),
        "IPL 2025 · Pathirana to Suryakumar": ("52fe8d28-c4ca-4257-a381-2860e2ffdbdd", 102),
        "SMAT 2025 · Shukla to Ramandeep": ("59c7d284-5593-4f95-b1dc-a85ad2c684e5", 124),
        "SMAT 2026 · Suyash to Jitesh": ("9bfcd718-f798-41be-aef7-dd248566aa29", 92),
    }
    mid, seq = presets[st.selectbox("Real match", list(presets), key="skill_case")]
    path = folder / "predictions.parquet"
    game = deliveries(path, path.stat().st_mtime_ns, mid)
    if game.empty:
        st.info("This game is outside the current test set.")
    else:
        inn = st.radio("Innings", [1, 2], index=1, horizontal=True)
        balls = game[game.innings.eq(inn)].set_index("seq")
        ids = balls.index.tolist()
        chosen = st.selectbox("Event sequence · wides leave gaps", ids, index=ids.index(seq) if inn==2 and seq in ids else 0,
                              format_func=lambda i: f"{i} · {balls.loc[i,'bowler']} to {balls.loc[i,'batter']}",
                              key=f"ball_{mid}_{inn}")
        r = balls.loc[chosen]
        year = r.date.year
        state = f"{r.need} needed from {120-r.balls_before}" if inn==2 else f"{120-r.balls_before} legal balls left"
        ground = r.ground if pd.notna(r.ground) else "Ground unknown"
        st.subheader(f"{r.batting_team} {r.before}/{r.down} · {state}")
        st.caption(f"{r.date.date()} · {ground} · estimated batting slot {r.slot} · {r.faced} balls already faced. "
                   f"Player coefficients use games before {year}. The league baseline uses earlier dates.")
        c = st.columns(4)
        c[0].metric("Average pair", f"{r.runs_context:.3f}")
        c[1].metric("Expected off bat", f"{r.runs_prediction:.3f}")
        c[2].metric("Expected charged", f"{r.charge_prediction:.3f}")
        c[3].metric("Bowler wicket", f"{r.wicket_prediction:.2%}")
        labels = ["Recent scoring + intercept","Competition","Ground","Innings and over","Chase pressure",
                  "Wickets down in phase","Batting slot","Balls faced in phase",r.batter,r.bowler]
        fields = ["league","ground","stage","pressure","resources","position","settled","striker","bowling_player"]
        parts = pd.DataFrame({"Component":labels, "Runs":[r.era_base]+[r["effect_"+k] for k in fields]})
        parts["Running total"] = parts.Runs.cumsum()
        st.dataframe(parts.round(4), hide_index=True, width="stretch")
        st.write(f"Actual off bat **{r.bat_runs}** · bowler wicket **{'yes' if r.bowler_wkt else 'no'}** · "
                 f"actual minus forecast **{r.bat_runs-r.runs_prediction:+.3f} runs**. One result alone cannot establish skill.")
        st.markdown("**Change one player and keep the situation fixed**")
        role = st.radio("Replace", ["Batter","Bowler"], horizontal=True)
        bat = role=="Batter"
        pool = ratings[(ratings.as_of==year)&(ratings.role==("batting" if bat else "bowling"))&
                       (ratings.weighted_balls>=100)].copy()
        options = dict(zip(pool.player+" · "+pool.player_key, pool.off_bat_effect))
        replacement = st.selectbox("Earlier record with at least 100 weighted attempts", ["Average player",*sorted(options)])
        delta = r.effect_bowling_player if bat else r.effect_striker
        forecast = max(0., parts.Runs.iloc[:8].sum()+delta+options.get(replacement,0.))
        st.metric("Revised expected runs off bat", f"{forecast:.3f}", f"{forecast-r.runs_prediction:+.3f} runs")
        st.caption("The comparison changes only one fitted run effect. It assumes the same batting slot and experience at the crease. It cannot tell us what would have happened.")

with board:
    a,b,c = st.columns(3)
    role = a.radio("Skill", ["Batting","Bowling"], horizontal=True)
    year = b.selectbox("Use matches before", sorted(ratings.as_of.unique(),reverse=True))
    minimum = c.number_input("Min. weighted attempts",0,10000,150,25)
    sub = ratings[(ratings.role==role.lower())&(ratings.as_of==year)&(ratings.weighted_balls>=minimum)]
    search = st.text_input("Find a player by name or ID")
    if search:
        sub = sub[(sub.player+" "+sub.player_key).str.contains(search, case=False, regex=False, na=False)]
    bat = role=="Batting"
    st.caption("Rates per 100 non-wide attempts across competitions. Higher fitted skill is better. "
               "The raw bowling rate includes no-balls and excludes wides. It differs from scorecard economy.")
    view = sub.sort_values("run_skill", ascending=False)[["player","player_key","balls","weighted_balls","raw_rate",
            "run_skill","wicket_skill","last_date"]].rename(columns={"player":"Player","player_key":"ID",
            "balls":"Attempts","weighted_balls":"Weighted","raw_rate":"Raw scored" if bat else "Raw charged",
            "run_skill":"Extra runs" if bat else "Runs saved","wicket_skill":"Wickets avoided" if bat else "Extra wickets",
            "last_date":"Last game"})
    st.dataframe(view.round(2), hide_index=True, width="stretch", height=430)
    reference = ratings.loc[ratings.as_of.eq(year),"wicket_reference"].iloc[0]
    st.caption(f"Wicket effects use a shared {reference:.2%} bowler-credit probability. Run-outs are excluded. "
               "Attempts lose half their weight in two years. Sparse records shrink toward a typical player. Zero represents the exposure-weighted training mix. "
               "Check IDs because providers may split identities. Batting position is inferred from first appearances.")
    st.download_button("Download selection", view.to_csv(index=False), file_name=f"{role}_{year}.csv")

with validate:
    st.subheader("How close were the forecasts?")
    target = st.radio("Outcome",["runs","charge","wicket"],horizontal=True,
                      format_func={"runs":"Off-bat runs","charge":"Runs charged","wicket":"Bowler wicket"}.get)
    scores = pd.read_csv(folder/"validation.csv")
    st.dataframe(scores.loc[scores.target.eq(target),["year","model","events","actual_100","forecast_100","bias_100","mse"]]
                 .sort_values(["year","model"]).round(6),hide_index=True,width="stretch")
    st.caption("Bias = actual minus forecast per 100. MSE is mean squared error, called Brier score for wickets. Lower is better. "
               "Joint fits both players. Context sets both to average. Without opponent refits with one player. "
               "No era freezes the trend. Constant uses the training mean. Locked 2025 retains pre-2025 coefficients with a daily trend.")
    if target=="runs":
        st.markdown("**Which inputs helped predict the next delivery?**")
        labels={"no_ground":"Venue","no_slot":"Estimated batting slot","no_state":"Match situation",
                "no_both_players":"Both player identities","without_opponent":"Bowler given batter",
                "no_era":"Scoring trend"}
        paired = pd.read_csv(folder/"paired.csv")
        gains = paired[paired.target.eq("runs") & paired.reference.isin(labels)].copy()
        gains["Input"] = gains.reference.map(labels)
        st.dataframe(gains.pivot(index="Input", columns="year", values="gain").round(5), width="stretch")
        st.caption("Each number is how much adding the input reduced squared error after refitting the other effects. "
                   "Positive means it helped. The venue and batting slot intervals include zero in all three seasons. "
                   "The situation includes over, innings, wickets down, required rate and balls faced.")
    with st.expander("By competition and paired comparisons"):
        for name in ["by_league","paired"]:
            table = pd.read_csv(folder/(name+".csv"))
            st.dataframe(table[table.target.eq(target)].round(6),hide_index=True,width="stretch")
        st.caption("Gain is the reduction in MSE with both players. Approximate 95% intervals cluster deliveries by match. Intervals spanning zero are inconclusive. No ground, no slot, no state and no both players each refit the run model with the named inputs omitted.")
    st.subheader("Do player rankings hold up?")
    st.write("For future raw bowling Impact, start with raw Impact per 100. The opponent adjustments ranked returning bowlers less accurately in both test years.")
    st.dataframe(pd.read_csv(folder/"impact_validation.csv").round(3),hide_index=True,width="stretch")
    st.caption("Spearman rank correlation against future raw Impact. Each player had 100+ attempts before 2025 and in the test year. Higher is better.")
    with st.expander("Run rates and context-adjusted results"):
        st.dataframe(pd.read_csv(folder/"ranking.csv").round(3),hide_index=True,width="stretch")
        st.caption("Annual refits. Raw compares against future rates. Neutral subtracts expected context for an average pair before averaging by player.")
    if (folder/"innings_review.csv").exists():
        report = pd.read_csv(folder/"innings_review.csv")
        st.download_button("Download review of flagged innings", (folder/"innings_review.csv").read_bytes(), file_name="innings_review.csv")
        st.caption(f"Win probability restored in {report.wp_available.sum()} of the original {len(report)} flagged innings. "
                   "Only complete, decided matches scheduled for 120 balls per side enter the skill models.")
footer()
