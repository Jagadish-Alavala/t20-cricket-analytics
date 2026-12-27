"""Compare fixed-role scenarios, historical forecasts and league contrasts."""
import json
import altair as alt
import pandas as pd
import streamlit as st
from lib import ROOT, header, footer

header("Global T20 translation","How might the same player perform in another competition?",
       eyebrow="Research · Stage 7")
folder = ROOT.parent/"stage7_global"
files = ["summary.json","scenarios.parquet","forecasts.csv","validation.csv","league_strength.csv",
         "calendar.csv","pilot_comparison.csv"]
if not all((folder/x).is_file() for x in files):
    st.info("Run .venv/bin/python -m metrics.global_translation from T20_Analytics_App to build the local models.")
    st.stop()


@st.cache_data(max_entries=8)
def cached(path,version):
    return pd.read_parquet(path) if path.suffix==".parquet" else pd.read_csv(path)


def read(name):
    path = folder/name
    return cached(path,path.stat().st_mtime_ns)


def table(d,cols,decimals=2):
    st.dataframe(d[list(cols)].rename(columns=cols).round(decimals),hide_index=True,width="stretch")


def interval(d,group,point,low,high,title,center=False):
    q = d[[group,point,low,high]].copy().round(3)
    q.columns = ["League","Estimate","Low","High"]
    y = alt.Y("League:N",title=None,sort=alt.SortField("Estimate",order="descending"))
    x = alt.X("Estimate:Q",scale=alt.Scale(zero=False),title=title)
    base = alt.Chart(q).encode(y=y,tooltip=["League","Estimate","Low","High"])
    band = base.mark_rule(strokeWidth=4,color="#60a5a6").encode(
        x=alt.X("Low:Q",scale=alt.Scale(zero=False),title=title),x2="High:Q")
    points = base.mark_circle(size=100,color="#f39b3c",opacity=1).encode(x=x)
    chart = band+points
    if center:
        chart += alt.Chart(pd.DataFrame({"zero":[0]})).mark_rule(strokeDash=[4,4],color="#9aa4ab").encode(x="zero:Q")
    st.altair_chart(chart.properties(height=max(115,len(q)*39)),width="stretch")


def choose(g,default,key):
    options = sorted((g.player+" · "+g.player_key).unique())
    i = next((i for i,s in enumerate(options) if s.startswith(default+" · ")),0)
    label = st.selectbox("Player",options,index=i,key=key)
    return g[g.player_key.eq(label.split(" · ")[-1])]


meta = json.loads((folder/"summary.json").read_text())
labels = {"strike_rate":"Batting strike rate","economy":"Bowling economy","wickets_100":"Wickets per 100 legal balls"}
target = st.radio("Outcome",list(labels),format_func=labels.get,horizontal=True,key="world_metric")
bat = target=="strike_rate"
leagues = meta["destinations"]
default = "Josh Philippe" if bat else "Mitchell Starc"
cal = read("calendar.csv")
last = cal.groupby("league").end.max()
st.caption(f"Men’s T20 · Before {meta['cutoff']} · Comparable IDs and at least 60 balls in another competition. "
           "Rates assume a season of 60+ balls. Selection and availability are separate questions.")
compare,strength,tests,case = st.tabs(["Player scenarios","League strength","Season tests","Replay a forecast"])
with compare:
    all_scenarios = read("scenarios.parquet")
    q = choose(all_scenarios[all_scenarios.target.eq(target)],default,"world_player_"+target)
    natural = q.usage.iloc[0]
    options = sorted(q.planned.unique())
    planned = st.radio("Assumed role",options,index=options.index(natural),horizontal=True,
                       key=f"world_role_{target}_{q.player_key.iloc[0]}")
    q = q[q.planned.eq(planned)].copy()
    q["through"] = q.destination.map(last)
    r = q.iloc[0]
    st.write(f"**{r.player}** · Previous role **{natural}** · {r.balls:,.0f} recorded balls in the recent sample · "
             f"{r.pp_share:.0%} powerplay · {r.death_share:.0%} death")
    interval(q,"destination","cal_forecast","cal_low80","cal_high80",labels[target]+" · 80% season range")
    table(q,{"destination":"Destination","through":"Last recorded game","cal_forecast":"Forecast",
          "cal_low80":"Low","cal_high80":"High","prior_balls":"Recent local balls","source":"Main external source",
          "direct":"Shared players"})
    st.caption("A destination is omitted if there are fewer than 60 balls in any one eligible external league. "
               "The model uses all recent history. Older records for Canada and the Caribbean limit comparability. "
               "Role changes are scenarios, with no guarantee of the same opportunities.")
    st.download_button("Download player scenarios",q.to_csv(index=False),file_name="global_player.csv")
with strength:
    ref = st.selectbox("Reference competition",leagues,index=leagues.index("T20 Blast"),key="world_ref")
    raw = read("league_strength.csv")
    g = raw[raw.reference.eq(ref)&raw.target.eq(target)&raw.league.ne(ref)].copy()
    if not st.checkbox("Show auxiliary competitions",key="world_aux"):
        g = g[g.league.isin(leagues)]
    g["through"] = g.league.map(last)
    st.write(f"**Positive values** mean players found it harder to beat local par than in {ref}. "
             "Each outcome has its own scale. Zero inside the 80% range indicates an uncertain direction.")
    interval(g,"league","difficulty","low","high","Difficulty relative to "+ref,True)
    table(g.sort_values("difficulty",ascending=False),{"league":"League","direct":"Shared with reference",
          "links":"Linked across pool","difficulty":"Difference","low":"Low","high":"High","through":"Last game"},3)
    st.caption("Estimates use within-player differences over four years. Indirect links also contribute. "
               "League scoring levels, selection effects, changing roles and mixed opposition can affect the comparison.")
with tests:
    v = read("validation.csv")
    a,b = st.columns(2)
    dest = a.selectbox("Destination",["All"]+leagues,key="world_destination")
    v = v[v.target.eq(target)&v.destination.eq(dest)]
    cohort = b.selectbox("Player group",v.cohort.unique(),key=f"world_cohort_{target}_{dest}")
    v = v[v.cohort.eq(cohort)]
    total = v[v.season.eq("Pooled")].iloc[0]
    a,b,c = st.columns(3)
    a.metric("Player-seasons",int(total.n))
    b.metric("80% range coverage",f"{total.coverage:.1%}")
    c.metric("Role match",f"{total.role_accuracy:.1%}")
    st.write("**Mean absolute error** · Lower is better. The baseline and model variants use corrections learned from earlier completed tests.")
    table(v,{"season":"Ending year","n":"Cases","raw_mae":"Raw source","cal_par_mae":"Destination baseline",
             "cal_no_leagues_mae":"Without difficulty","cal_forecast_mae":"Stage 7","bias":"Signed bias"},3)
    if cohort=="All":
        st.caption(f"Reduction versus destination baseline {total.cal_par_mae-total.cal_forecast_mae:+.3f} · "
                   f"95% player bootstrap interval {total.cal_par_low:.3f} to {total.cal_par_high:.3f}. "
                   "Small groups and shared season shocks limit confidence.")
    st.caption("BBL is labeled by ending year. Blank seasons have no eligible test. No recent destination balls means no recorded exposure in the two-year sample.")
    st.download_button("Download selected tests",v.to_csv(index=False),file_name="translation_tests.csv")
    if bat:
        with st.expander("BBL to Blast · matched cases from the earlier pilot"):
            table(read("pilot_comparison.csv"),{"season":"Season","n":"Cases","bbl_sr_mae":"Raw BBL",
                  "relative_mae":"Pilot","forecast_mae":"Before correction","cal_forecast_mae":"Stage 7"})
with case:
    f = read("forecasts.csv")
    f = f[f.target.eq(target)]
    a,b = st.columns(2)
    dest = a.selectbox("Historical destination",leagues,index=leagues.index("T20 Blast" if bat else "BBL"),
                       key="world_historical_"+target)
    f = f[f.destination.eq(dest)]
    year = b.selectbox("Ending year",sorted(f.season.unique(),reverse=True),key=f"world_year_{dest}")
    player = choose(f[f.season.eq(year)],default,f"world_replay_{target}_{dest}_{year}").iloc[0]
    st.write(f"Before **{player.cutoff}** · {player.source} supplied {player.source_balls:.0f} balls · "
             f"{player.prior_balls:.0f} recent balls in {dest} · projected role **{player.planned}**")
    for col,(name,val) in zip(st.columns(4),[("Source rate",player.raw),("Destination par",player.par),
               ("Stage 7",player.cal_forecast),("Recorded",player.actual)]):
        col.metric(name,f"{val:.2f}")
    st.write("**Rebuild the forecast**")
    parts = pd.DataFrame({"Component":["Destination par","Situation and venue mix","Role effect","Player skill",
                                        "League adjustment","Earlier forecast correction"],
                          "Amount":[player.par,player.context,player.role_effect,player.skill,player.league_shift,player.correction]})
    parts["Running forecast"] = parts.Amount.cumsum()
    st.dataframe(parts.round(3),hide_index=True,width="stretch")
    st.info(f"80% range {player.cal_low80:.2f} to {player.cal_high80:.2f} · "
            f"Recorded role {player.actual_usage} · {player.actual_balls:.0f} balls. "
            f"Absolute miss {abs(player.cal_forecast-player.actual):.2f}.")
    st.caption("Every player estimate uses a shared skill and a role adjustment. The league term compares the destination "
               "with the player's weighted competition history. Calibration uses only previously finished seasons.")
footer()
