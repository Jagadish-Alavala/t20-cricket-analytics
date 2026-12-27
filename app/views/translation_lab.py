"""Local season-by-season domestic transfer study."""
import json

import pandas as pd
import streamlit as st
from lib import ROOT, header, footer

folder = ROOT.parent / "stage4_translation"
header("Domestic to IPL", "Which domestic skills repeat when a player moves to the IPL?", eyebrow="Research · Stage 4")
files = ["forecasts.csv", "contributions.csv", "carryover.csv", "validation.csv", "skill_gain.csv",
         "summary.json", "coverage.csv", "opportunity.csv", "component_forecasts.csv", "direct_skill.csv"]
if not all((folder / name).exists() for name in files):
    st.info("Build the local reports with .venv/bin/python -m metrics.ipl_translation from T20_Analytics_App.")
    st.stop()


@st.cache_data(max_entries=12)
def read(path, modified):
    return pd.read_parquet(path) if path.suffix==".parquet" else pd.read_csv(path)


def load(name):
    path = folder / (name+".csv")
    return read(path, path.stat().st_mtime_ns)


summary = json.loads((folder / "summary.json").read_text())
pro = summary["season"]
pred = load("forecasts")
names = {"strike_rate":"Batting strike rate","economy":"Bowling economy","wickets_100":"Wickets per 100 legal balls"}
target = st.radio("IPL outcome", list(names), format_func=names.get, horizontal=True, key="transfer_target")
role = "batting" if target=="strike_rate" else "bowling"
bat = role=="batting"
balls = "balls faced" if bat else "legal balls"
pred = pred[pred.target==target].copy()
scored = pred[pred.status=="evaluated"]
st.caption(f"Men’s T20 · {summary['first_test']}–{pro-1} · {len(scored)} player-seasons · "
           f"{scored.player_key.nunique()} players · {(~scored.seen_ipl).sum()} with no prior recorded IPL batting or bowling. "
           f"Minimum 60 domestic and 60 IPL {balls}.")
metrics = {"six":"Sixes","boundary":"Fours or sixes","rotation":"Ones, twos or threes",
           "dot":"Dots","credit":"Bowler-credited wickets","scoring":"Runs off bat" if bat else "Runs charged",
           "wide_rate":"Wide runs"}
if not bat:
    for k in ["six","boundary","rotation"]:
        metrics[k] += " conceded"
skills, player, evidence, future = st.tabs(["What carries over?", "Player walkthrough", "Season tests", "Projections"])

with skills:
    st.subheader("Does the same skill repeat?")
    if bat:
        st.write("Six-hitting showed the clearest batting signal. Adding domestic six frequency improved IPL six forecasts in every test year. Check the strike-rate forecast separately.")
    else:
        st.write("Boundary frequency carried over more consistently than wicket frequency. A bowler allowing many singles may also be protecting the boundary. Consider those rates together.")
    data = load("carryover").merge(load("direct_skill"),on=["role","skill","n"],suffixes=("_rank","_gain"))
    data = data[data.role==role].sort_values("correlation",ascending=False)
    pct = data[["skill","correlation","low_rank","high_rank","gain","low_gain","high_gain","better"]].copy()
    pct["skill"] = pct.skill.map(metrics)
    pct.columns = ["Metric per 100", "Rank r","r low","r high","Error saved","Gain low","Gain high","Years better"]
    st.dataframe(pct.round(4), hide_index=True, width="stretch")
    st.caption(f"Rates per 100 {balls}. Rank r compares domestic and IPL rankings within each season. "
               "Error saved is the reduction in mean absolute error for that same rate after adding domestic performance to a model with prior IPL history and role. "
               "Intervals use 2,000 player-level bootstrap draws. Intervals spanning zero are inconclusive.")
    skill = st.selectbox("Inspect a skill", data.skill.tolist(),format_func=metrics.get,
                         index=data.skill.tolist().index("six" if bat else "boundary"),key="component_"+role)
    row = data[data.skill==skill].iloc[0]
    st.dataframe(pd.DataFrame([{"Season":year,"Rank correlation":row[f"{year}_rank"],
        "Error saved per 100":row[f"{year}_gain"]} for year in range(summary["first_test"],pro)]).round(4),
        hide_index=True,width="stretch")
    st.subheader(f"What improved {names[target].lower()} forecasts?")
    g = load("skill_gain")
    view = g[g.target==target][["group","mae_gain","low","high","seasons_better"]].copy()
    view["group"] = view["group"].map({"run_rate":"Scoring rate","boundaries":"Fours and sixes","dots_rotation":"Dots and running",
        "wicket":"Bowler wickets","phase":"Scoring by phase","pace_spin":"Pace and spin","wides":"Wides"})
    view.columns = ["Domestic skill group","Error saved","Low","High","Years better"]
    st.dataframe(view.sort_values("Error saved",ascending=False).round(4),hide_index=True,width="stretch")
    st.caption("Add one skill group at a time to the role model. The gains overlap. They cannot be added. These are exploratory tests.")

with player:
    seasons = sorted(scored.season.unique(), reverse=True)
    year = st.selectbox("Test season",seasons,index=seasons.index(2025) if 2025 in seasons else 0)
    sample = scored[scored.season==year].copy()
    sample["label"] = sample.dom_player+" · "+sample.player_key
    options = sorted(sample.label)
    preferred = "Priyansh Arya" if bat else "Prince Yadav"
    pick = st.selectbox("Player",options,index=next((i for i,v in enumerate(options) if v.startswith(preferred+" ·")),0),
                        key=f"transfer_{year}_{role}")
    r = sample[sample.label==pick].iloc[0]
    st.write(f"**{r.dom_player}** · {r.sources} · {r.dom_balls} domestic and {int(r.prior_balls)} recent IPL {balls} before {r.cutoff}. "
             f"Tested on {int(r.actual_balls)} IPL {balls} in {year}.")
    cols = st.columns(4)
    for c,k in zip(cols,["domestic","league","full","observed"]):
        c.metric({"domestic":"Domestic","league":"Trailing IPL","full":"Full forecast","observed":"Recorded IPL"}[k],f"{r[k]:.2f}")
    st.write(f"The forecast missed by **{abs(r.full-r.observed):.2f}**. Carrying the domestic rate straight across missed by **{abs(r.domestic-r.observed):.2f}**.")
    cf = load("component_forecasts")
    rates = cf[(cf.player_key==r.player_key)&(cf.season==year)&(cf.role==role)][["skill","domestic","control","translated","observed"]].copy()
    rates["skill"] = rates.skill.map(metrics)
    rates.columns = ["Metric per 100","Domestic","Control","Translated","Recorded IPL"]
    st.dataframe(rates.round(2),hide_index=True,width="stretch")
    st.caption("Separate models forecast each rate per 100. For economy, multiply runs charged per 100 by 0.06. Separate model forecasts may differ.")
    path = folder/"matches.parquet"
    if path.exists():
        with st.expander("Inspect the matches behind these numbers"):
            m = read(path, path.stat().st_mtime_ns)
            m = m[(m.player_key==r.player_key)&(m.role==role)]
            cutoff = pd.Timestamp(r.cutoff)
            history = m.league.ne("IPL") & m.date.between(cutoff-pd.Timedelta(days=summary["window_days"]),cutoff,inclusive="left")
            actual = m.league.eq("IPL") & m.date.dt.year.eq(year)
            cols = ["date","league","fixture","runs","balls","boundaries","sixes"]
            if not bat:
                cols.append("credited_wickets")
            st.caption("For bowling, runs include charged extras and the denominator is legal balls. Boundary counts use off-bat fours and sixes.")
            st.dataframe(m.loc[history|actual,cols],hide_index=True,width="stretch")
    with st.expander("Rebuild the full forecast"):
        df = load("contributions")
        terms = df[(df.player_key==r.player_key)&(df.target==target)&(df.season==year)].iloc[0].drop(
            ["player_key","role","target","season"]).dropna().astype(float)
        terms = terms.reindex(["environment","intercept"]+[k for k in terms.index if k not in ("environment","intercept")])
        table = pd.DataFrame({"Term":terms.index.str.replace("_"," "),"Change":terms.values,"Total":terms.cumsum().values})
        st.dataframe(table.round(4),hide_index=True,width="stretch")
        st.caption("Start with the previous two IPL seasons. Add the fitted intercept and each standardised feature times its coefficient. Effects are associations. They do not establish causes.")

with evidence:
    threshold = st.radio("Minimum balls in both periods", [30,60,90],index=1,horizontal=True)
    cohort = st.radio("Earlier IPL record",["all","new","returning"], horizontal=True,
                      format_func={"all":"All","new":"No earlier record","returning":"Returning"}.get)
    results = load("validation")
    v = results[(results.minimum==threshold)&(results.target==target)&(results["sample"]==cohort)]
    table = v[["season","n","domestic_mae","league_mae","prior_mae","ipl_only_mae","role_model_mae","full_mae"]].copy()
    table.columns = ["Season","Cases","Raw domestic","IPL average","Shrunk IPL","IPL only","Role","Full"]
    st.dataframe(table.round(3),hide_index=True,width="stretch")
    st.caption("Mean absolute error · lower is better. Each player-season counts once. Each test uses only earlier seasons for fitting. "
               "The IPL average uses the preceding two seasons. Shrunk IPL blends the player's rate with 150 balls at that average. "
               "The role model adds domestic workload, phase usage and competition mix to the fitted IPL history model.")
    st.write("A missing record can mean no opportunity, missing commentary or an unresolved identity. Below the threshold, ability remains unevaluated.")
    with st.expander("Coverage and opportunity"):
        opportunity = load("opportunity")
        st.dataframe(opportunity[opportunity.role==role],hide_index=True,width="stretch")
        st.caption("Opportunity counts use 60 balls. Domestic history uses complete, decided 120-ball fixtures. IPL outcomes include available regulation play except the suspended 8 May 2025 fixture.")
        st.dataframe(load("coverage"),hide_index=True,width="stretch")
        st.caption("Listed fixtures come from the local match index. The Maharaja Trophy has gaps. APL has no separately identifiable record. SMAT supplies most of the test evidence.")
    st.download_button("Download all tests",(folder/"validation.csv").read_bytes(),file_name="translation_validation.csv")

with future:
    st.subheader(f"Conditional {pro} projections")
    st.caption("The projections include every recorded player meeting the workload threshold, including those without a linked BCCI ID. "
               "Confirm player identity and eligibility before making a shortlist.")
    st.caption(f"Data before {summary['cutoff']}. These estimates assume a player receives enough opportunities. They do not predict selection or auction value.")
    q = pred[pred.status=="projection"].copy()
    lg = st.selectbox("Played in",["All","SMAT","TNPL","Maharaja Trophy","DPL","T20 Mumbai"])
    if lg!="All":
        q = q[q.sources.str.contains(lg,regex=False)]
    search = st.text_input("Player name or ID")
    if search:
        q = q[(q.dom_player+" "+q.player_key).str.contains(search,case=False,regex=False,na=False)]
    q = q.sort_values("dom_balls",ascending=False)[["dom_player","player_key","sources","dom_balls","prior_balls",
        "domestic","league","prior","role_model","full"]]
    q.columns = ["Player","ID","Leagues","Domestic balls","Recent IPL balls","Domestic","IPL average","Shrunk IPL","Role","Full"]
    st.dataframe(q.round(2),hide_index=True,width="stretch")
    st.caption("Sorted by domestic sample. Use Shrunk IPL for strike rate, Role for economy and IPL average for wickets as simple starting points based on pooled errors. Provider IDs may split a player's history.")
    st.download_button("Download this selection",q.to_csv(index=False),file_name=f"{pro}_{target}.csv")
footer()
