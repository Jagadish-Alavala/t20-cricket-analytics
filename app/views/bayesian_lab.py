"""Local Stage 5 projections. No fitting on a Streamlit rerun."""
import json
import altair as alt
import pandas as pd
import streamlit as st
from lib import ROOT, header, footer

header("Bayesian projections", "Compare a player's estimated rate with the range of results possible in one IPL season.",
       eyebrow="Research · Stage 5")
folder = ROOT.parent / "stage5_bayes"
if not all((folder/name).is_file() for name in ["forecasts.csv","summary.json","coverage.csv","validation.csv"]):
    st.info("From T20_Analytics_App, run .venv/bin/python -m metrics.bayesian_translation to build local projections.")
    st.stop()


@st.cache_data(max_entries=4)
def load(path, version):
    return pd.read_csv(path)


def read(name):
    path = folder / (name+".csv")
    return load(path,path.stat().st_mtime_ns)


meta = json.loads((folder/"summary.json").read_text())
last = meta["projection"]
targets = {"strike_rate":"Strike rate","economy":"Economy","wickets_100":"Wickets per 100 legal balls"}
target = st.radio("Outcome",list(targets),format_func=targets.get,horizontal=True,key="bayes_target")
bat = target=="strike_rate"
is_count = target=="wickets_100"
data = read("forecasts")
data = data[data.target==target].copy()
v = read("validation")
v = v[v.target==target]
c = read("coverage")
c = c[c.target==target]
total = v[(v.season=="pooled")&(v.cohort=="all")].iloc[0]
st.caption(f"{meta['first']}–{meta['last']} · {total.n} evaluated player-seasons · {total.players} players. "
           "At least 60 balls in each competition window. All results are conditional on playing opportunities.")
one,two,three = st.tabs(["Player forecast","Season tests","Projection list"])

with one:
    a,b,e = st.columns([1,2,1])
    years = sorted(data.season.unique(),reverse=True)
    year = a.selectbox("Season",years,index=years.index(2025) if 2025 in years else 0,key="bayes_year")
    g = data[data.season.eq(year)&data.status.isin(["evaluated","projection"])].copy()
    g["label"] = g.dom_player+" · "+g.player_key
    choices = sorted(g.label)
    default = {"strike_rate":"Priyansh Arya","economy":"Varun Chakravarthy","wickets_100":"Prince Yadav"}[target]
    pick = b.selectbox("Player", choices,index=next((i for i,x in enumerate(choices) if x.startswith(default+" ·")),0),
                       key=f"bayes_{target}_{year}")
    r = g[g.label==pick].iloc[0]
    level = e.selectbox("Interval (%)",[50,80,95],index=1,key="bayes_level")
    unit = "balls faced" if bat else "legal balls"
    style = "" if bat else f" · {r['style']}"
    st.subheader(f"{r.dom_player} · {r.usage}{style}")
    st.caption(f"{r.sources} · {r.dom_balls} domestic and {int(r.prior_balls)} recent IPL {unit} before {r.cutoff}. "
               f"{r.past_rows} earlier paired player-seasons for this player. The role group supplied {r.group_rows} training examples.")
    cols = st.columns(4)
    for col,k,label in zip(cols,["domestic","stage4","stage5","observed"],["Domestic","Stage 4","Stage 5","IPL result"]):
        col.metric(label, "Pending" if pd.isna(r[k]) else f"{r[k]:.2f}")
    ranges = pd.DataFrame([dict(range=label,low=r[f"{prefix}low{level}"],high=r[f"{prefix}high{level}"],
                                 centre=r.latent_median if prefix=="skill_" else r.stage5)
                           for label,prefix in [("Underlying rate","skill_"),("Season outcome",""),("Adjusted outcome","adj_")]])
    y = alt.Y("range:N",sort=ranges.range.tolist(),title=None)
    base = alt.Chart(ranges).encode(y=y,x=alt.X("low:Q",scale=alt.Scale(zero=False),title=targets[target]),
        tooltip=["range:N",alt.Tooltip("low:Q",format=".2f"),alt.Tooltip("high:Q",format=".2f")])
    chart = base.mark_rule(strokeWidth=8,opacity=.52,color="#16a394").encode(x2="high:Q")
    chart += base.mark_point(filled=True,size=100,color="#2673bd").encode(x="centre:Q")
    if pd.notna(r.observed):
        chart += alt.Chart(pd.DataFrame({"actual":[r.observed]})).mark_rule(color="#e88522",strokeDash=[5,4],strokeWidth=2).encode(x="actual:Q")
    st.altair_chart(chart.properties(height=145),width="stretch")
    low,high = r[f"low{level}"],r[f"high{level}"]
    verdict = "" if pd.isna(r.observed) else (" The recorded result fell inside." if low<=r.observed<=high else " The recorded result fell outside.")
    st.write(f"**{level}% season interval**  {low:.2f} to {high:.2f}.{verdict}")
    st.caption("Blue marks the underlying median or the season forecast. Orange marks the recorded result when available. "
               "The season range adds a new season, uncertain workload and match variability. The adjusted range uses errors in earlier test seasons. "
               "Use the season ranges when judging results.")
    with st.expander("Rebuild this forecast"):
        st.write(f"Domestic powerplay share {r.pp_share:.1%} · death share {r.death_share:.1%}. "
                 "Batters with at least 40% in the powerplay enter the top-order group, then 23% at the death qualifies a finisher. "
                 "For bowlers the death threshold of 30% takes priority over the 40% powerplay threshold. Remaining players enter the middle group.")
        st.write(f"League anchor {r.league_rate:.3f} plus recent IPL adjustment {r.history_shift:+.3f}.")
        if is_count:
            st.caption("Take the natural logarithm of this starting rate, add the fitted terms and variance correction, then exponentiate the final sum.")
        labels = {"offset":"Starting log rate" if is_count else "Starting rate","common":"Shared effects",
                  "skills":"Domestic performance","role_term":"Role and style","player_term":"Returning player"}
        if is_count:
            labels["log_adjustment"]="Variance correction"
        table = pd.DataFrame({"Component":list(labels.values()),"Amount":[r[k] for k in labels]})
        table["Running sum"] = table.Amount.cumsum()
        st.dataframe(table.round(5),hide_index=True,width="stretch")
        st.caption(f"Median simulated workload {int(r.workload_median)} {unit}. "
                   "A role describes earlier domestic usage. IPL teams can give the player a different job.")

with two:
    groups = list(v.cohort.unique())
    cohort = st.selectbox("Compare the same cases",groups,format_func=lambda k:{"all":"All players","new":"No prior IPL record",
                          "returning":"Returning players"}.get(k,k),key=f"bayes_cohort_{target}")
    selected = v[v.cohort.eq(cohort)]
    summary = selected[selected.season=="pooled"].iloc[0]
    a,b,e = st.columns(3)
    a.metric("Stage 4 MAE",f"{summary.stage4_mae:.3f}")
    b.metric("Stage 5 MAE",f"{summary.stage5_mae:.3f}")
    e.metric("Error saved",f"{summary.stage4_gain:+.3f}")
    st.caption(f"95% interval for error saved across {summary.players} players, resampled by player, "
               f"{summary.stage4_low:+.3f} to {summary.stage4_high:+.3f}. An interval containing zero is inconclusive.")
    view = selected[["season","n","stage4_mae","stage5_mae","pooled_mae","no_skills_mae","league_rate_mae"]].copy()
    view.columns = ["Season","Cases","Stage 4","Stage 5","No roles","No skill terms","League anchor"]
    st.dataframe(view.round(3),hide_index=True,width="stretch")
    st.caption("Lower mean absolute error is better. No roles drops role effects and bowling style. No skill terms keeps role and workload but removes domestic performance. "
               "All comparisons use the Stage 4 sample. Model choices reflect inspection of these seasons.")
    st.markdown("**How often did the interval contain the outcome?**")
    level2 = st.radio("Nominal coverage (%)",[50,80,95],index=1,horizontal=True)
    cal = c[c.cohort.eq(cohort)&c.level.eq(level2)][["season","method","n","hits","coverage","mean_width","interval_score"]].copy()
    cal["coverage"] *= 100
    cal.columns = ["Season","Method","Cases","Inside","Coverage (%)","Mean width","Interval score"]
    st.dataframe(cal.round(3),hide_index=True,width="stretch")
    st.caption("Stage 4 supplied point estimates. These interval checks apply to Stage 5. A lower interval score rewards a narrow range with fewer large misses. "
               "The 2022 raw and adjusted ranges coincide because no earlier test residuals were available.")
    st.download_button("Download validation",v.to_csv(index=False),file_name=f"stage5_{target}_tests.csv")

with three:
    st.subheader(f"{last} conditional projections")
    st.caption(f"Records before {meta['cutoff']}. Sorted by domestic workload. Check linked IDs, role and eligibility before shortlisting.")
    q = data[data.season.eq(last)].copy()
    select = st.multiselect("Domestic roles",sorted(q.usage.unique()),key=f"usage_{target}")
    if select:
        q = q[q.usage.isin(select)]
    search = st.text_input("Name or provider ID",key="bayes_search")
    if search:
        q = q[(q.dom_player+" "+q.player_key).str.contains(search,regex=False,case=False,na=False)]
    q = q.sort_values("dom_balls",ascending=False)
    view = q[["dom_player","player_key","usage","dom_balls","prior_balls","stage4","stage5","low80","high80"]].copy()
    view.columns = ["Player","ID","Role","Domestic balls","Recent IPL balls","Stage 4","Stage 5","80% low","80% high"]
    st.dataframe(view.round(2),hide_index=True,width="stretch",height=400)
    st.download_button("Download selection",q.to_csv(index=False),file_name=f"bayesian_{last}_{target}.csv")
footer()
