"""Local Stage 8 rankings and backtests. All fitting is offline."""
import json
import pandas as pd
import streamlit as st
from lib import ROOT,header,footer
from replacement_math import rank, PHASE

header("Replacement finder","Find a similar player or protect a role when a player drops out.",
       eyebrow="Research · Stage 8")
folder = ROOT.parent/"stage8_replacements"
files = ["summary.json","profiles.parquet","conditions.csv","validation.csv","cases.csv","coverage.csv","frozen_shortlists.csv"]
if not all((folder/f).is_file() for f in files):
    st.info("Run .venv/bin/python -m metrics.replacements from T20_Analytics_App after building Stage 7.")
    st.stop()


@st.cache_data(max_entries=7)
def cached(file,version):
    return pd.read_parquet(file) if file.suffix==".parquet" else pd.read_csv(file)


def read(name):
    f = folder/name
    return cached(f,f.stat().st_mtime_ns)


def table(d,names,digits=2):
    st.dataframe(d[list(names)].rename(columns=names).round(digits),hide_index=True,width="stretch")


def choose(d,default,key):
    names = sorted((d.player+" · "+d.player_key).unique())
    idx = next((j for j,label in enumerate(names) if label.startswith(default+" · ")),0)
    val = st.selectbox("Player to replace",names,index=idx,key=key)
    return d[d.player_key.eq(val.split(" · ")[-1])].iloc[0]


meta = json.loads((folder/"summary.json").read_text())
leagues = meta["leagues"]
a,b = st.columns([1,1])
role = a.radio("Discipline",["batting","bowling"],format_func=str.title,horizontal=True,key="rep_role")
bat = role=="batting"
dest = b.selectbox("Destination",leagues,index=leagues.index("T20 Blast" if bat else "BBL"),key="rep_dest_"+role)
metric = "SR" if bat else "Economy"
p = read("profiles.parquet")
p = p[p.role.eq(role)&p.destination.eq(dest)]
latest = p[p.season.eq(0)]
st.caption(f"Evidence before {meta['before']} · Matching by historical role"+("" if bat else " and pace/spin")+
           ". Check contracts, eligibility, fitness and squad needs separately. Results are for a single discipline.")
one,two,three = st.tabs(["Build a shortlist","Replay a season","Validation"])
with one:
    player = choose(latest,"Josh Philippe" if bat else "Mitchell Starc",f"rep_player_{role}_{dest}")
    pool = latest[latest.usage.eq(player.usage)&latest.family.eq(player.family)]
    venues = read("conditions.csv")
    venues = venues[venues.destination.eq(dest)&venues.season.eq(0)]
    a,b = st.columns(2)
    mode = a.radio("Ranking",["replacement","similar"],format_func=lambda s:{"replacement":"Replacement","similar":"Most similar"}[s],
                   horizontal=True,key="rep_mode")
    ground = b.selectbox("Playing conditions",venues.site.to_list(),key="rep_site_"+dest)
    setting = venues[venues.site.eq(ground)].iloc[0]
    if mode=="similar":
        st.caption("Closest overall skill profile. The same gap counts equally in either direction.")
    else:
        st.caption("60% similarity distance + 25% projected shortfall + 15% evidence penalty. Smaller distances are better.")
    st.write(f"**{player.player} · {player.usage} · {player['style']}** · {player.balls:,} recent balls · "
             f"Stage 7 {metric} **{player.rate:.2f}** (80% range {player.low:.2f}–{player.high:.2f})"+
             ("" if bat else f" · {player.wk_rate:.2f} wickets per 100"))
    st.caption(f"{int(setting.matches)} prior games through {setting.through} · "
               f"{setting.spin_mix:.1%} spin · {setting.left_mix:.1%} left-handed batting · "
               f"{setting.run_delta:+.1f} off-bat runs per 100 versus local season par. "
               "Conditions reweight the skill comparison. The projected rates are league-wide.")
    q = rank(pool,player.player_key,setting,mode)
    with st.expander("Filter candidates"):
        minimum = st.slider("Minimum recent balls",120,960,120,60,key="rep_min")
        prior = st.selectbox("Destination experience",["Any","Has recent balls","No recent balls"],key="rep_prior")
        same = bat and st.checkbox("Same batting hand",key="rep_match_hand")
        source = st.multiselect("Main competition in recent history",sorted(q.source.unique()),key=f"rep_source_{dest}_{role}_{player.usage}_{player.family}")
    q = q[q.balls.ge(minimum)].copy()
    if prior!="Any":
        q = q[q.prior_balls.gt(0) if prior=="Has recent balls" else q.prior_balls.eq(0)]
    if same:
        q = q[q["style"].eq(player["style"])]
    if source:
        q = q[q.source.isin(source)]
    if q.empty:
        st.info("No matching alternatives. Try fewer filters.")
    else:
        q["rank"] = range(1,len(q)+1)
        score = "distance_"+mode
        st.subheader(f"{len(q)} alternatives · first ten shown")
        names = {"rank":"#","player":"Candidate","source":"Main league","style":"Hand" if bat else "Type",
                 "balls":"Recent balls","prior_balls":"Local balls","rate":metric}
        if not bat:
            names["wk_rate"]="Wkts/100"
        names.update({score:"Distance","distance_downside":"Shortfall","distance_evidence_penalty":"Thin evidence"})
        table(q.head(10),names,3)
        st.download_button("Download filtered rankings",q.to_csv(index=False),file_name="shortlist.csv")
        choices = (q.player+" · "+q.player_key).to_list()
        label = st.selectbox("Inspect an alternative",choices,key=f"rep_inspect_{dest}_{player.player_key}_{role}_{mode}_{ground}")
        alt = q[q.player_key.eq(label.split(" · ")[-1])].iloc[0]
        st.write(f"**{alt.player}** · Rank {alt['rank']} · {metric} **{alt.rate:.2f}** (80% range {alt.low:.2f}–{alt.high:.2f})"
                 f" · League adjustment {alt['shift']:+.2f}")
        phase = PHASE[player.usage]
        fields = {"pp_share":"Powerplay share (%)","death_share":"Death share (%)","four_six":"4/6 rate","six":"Six rate",
                  "dot":"Dot rate","credit":"Credited dismissal rate",phase:"Role phase · "+metric,
                  "a":"Against pace" if bat else "Against right-handers","b":"Against spin" if bat else "Against left-handers",
                  "lower":"Lower-scoring venues","higher":"Higher-scoring venues"}
        if not bat:
            fields["wide"]="Wide rate"
        def vals(r):
            return [r[k]*100 if k.endswith("share") else r[k] for k in fields]
        view = pd.DataFrame({"Measure":fields.values(),"Target":vals(player),"Alternative":vals(alt),
                "Alternative weighted balls":[round(alt[k+"_evidence"]) if k+"_evidence" in alt else round(alt.effective_balls) for k in fields]})
        st.dataframe(view.round(2),hide_index=True,width="stretch")
        st.caption("Shares are raw. Other rows show shrunk differences from competition and edition par. Event rates are per 100 balls. "
                   "Matchups, role phase and ground rows use "+metric+" points. Negative economy gaps favor the bowler. "
                   "Zero weighted balls means missing split evidence.")
        st.write(f"**Distance breakdown** · Similarity {alt.distance_similar:.3f} · Shortfall {alt.distance_downside:.3f} · "
                 f"Evidence penalty {alt.distance_evidence_penalty:.3f} · Replacement {alt.distance_replacement:.3f}")
        st.caption("A lower score is a closer fit. Distances are not percentages or probabilities. Filters apply to candidates only.")
cases = read("cases.csv")
cases = cases[cases.role.eq(role)&cases.destination.eq(dest)]
with two:
    if cases.empty:
        st.info("No qualifying historical comparisons.")
    else:
        year = st.selectbox("Ending year",sorted(cases.season.unique(),reverse=True),key=f"rep_hist_{dest}_{role}")
        c = cases[cases.season.eq(year)]
        r = choose(c,"Travis Head" if dest=="IPL" and bat else ("Josh Philippe" if bat else "Mitchell Starc"),
                   f"rep_case_{role}_{dest}_{year}")
        st.subheader("What the scout could have seen")
        st.write(f"Before **{r.cutoff}** · {r.usage} · {r.pool_n} alternatives · {r.recorded} of five later recorded 60+ balls here.")
        pool = p[p.season.eq(year)].set_index("player_key")
        ids = r.top5.split("|")
        observed = read("frozen_shortlists.csv")
        observed = observed[observed.season.eq(year)&observed.destination.eq(dest)&observed.role.eq(role)]
        five = pool.loc[ids].copy()
        five["appeared"] = five.index.isin(observed.player_key)
        table(five,{"player":"Preseason top five","source":"Main league","rate":metric,"prior_balls":"Earlier local balls","appeared":"Later reached 60+"})
        st.subheader("What we could check after the season")
        st.write(f"**{r.player}** recorded {r.actual:.2f} {metric} from {r.actual_balls} balls. "
                 f"{r.qualified_peers} alternatives met the same 60-ball test threshold.")
        rows = []
        for method,description in [("source","Raw rate"),("stage7","Stage 7 rates"),("similar","Similar"),("replacement","Replacement")]:
            rows.append({"Method":description,"Candidate":r[method+"_name"],"Actual "+metric:r[method+"_actual"],
                         "Actual role":r[method+"_usage"],"Profile gap":r[method+"_profile"],"Replacement loss":r[method+"_loss"]})
        st.dataframe(pd.DataFrame(rows).round(3),hide_index=True,width="stretch")
        st.caption("This second list restricts the original rankings to players with observable outcomes. "
                   "They could be teammates or unavailable. These are hypothetical alternatives.")
with three:
    scope = st.radio("Test scope",["All",dest],horizontal=True,key="rep_scope_"+dest)
    v = read("validation.csv")
    v = v[v.destination.eq(scope)&v.role.eq(role)]
    if not v.empty:
        job = st.selectbox("Historical role",v.usage.unique(),key=f"rep_val_{role}_{scope}")
        v = v[v.usage.eq(job)]
        r = v[v.season.eq("Pooled")].iloc[0]
        st.write("**Replacement loss** · Lower is better. 45% rate shortfall, 25% change in phase usage and 30% change in delivery outcomes.")
        table(v,{"season":"Season","n":"Queries","average_loss":"All peers","source_loss":"Raw rate","stage7_loss":"Stage 7 rates",
                 "neutral_loss":"No conditions","replacement_loss":"Stage 8"},3)
        if pd.notna(r.loss_low):
            st.caption(f"Mean reduction vs Stage 7 rates {r.loss_gain:+.3f} · 95% interval resampling league seasons "
                       f"{r.loss_low:+.3f} to {r.loss_high:+.3f}.")
        st.write("**Similarity** · Counts both directions of the rate gap. The last two columns are absolute differences in "+metric+".")
        table(v,{"season":"Season","stage7_profile":"Stage 7 profile gap","similar_profile":"Stage 8 similar",
                 "stage7_rate_gap":"Stage 7 "+metric,"replacement_rate_gap":"Replacement "+metric},3)
        st.caption("These comparisons require three other qualifying players. Annual rows combine competitions by ending year.")
    st.write("**Global top-five follow-up** · All roles in the selected discipline, including groups with fewer comparable players.")
    cv = read("coverage.csv")
    table(cv[cv.role.eq(role)&cv.destination.eq(scope)],{"season":"Season","queries":"Queries","any_rate":"Stage 7 any 60+",
             "any_recorded":"Stage 8 any 60+","recorded_picks":"Observed picks","total_picks":"All picks"})
    st.caption("Missing follow-up means we cannot observe the rate in that competition. A player may have played elsewhere.")
    if (folder/"venue_validation.csv").exists():
        st.write("**Does choosing a ground help?** · All destinations for this discipline")
        st.caption("Each comparison requires 30 balls per player at that ground in the test season and three observable peers. "
                   "Compare the same replacement score under two different sets of conditions.")
        sites = read("venue_validation.csv")
        table(sites[sites.role.eq(role)],{"season":"Ending year","n":"Queries","venues":"Grounds",
                   "changed":"Different pick","default_loss":"League mix","ground_loss":"Specific ground"},4)
        st.caption("Named grounds changed few picks. Use the comparison as a sensitivity check.")
footer()
