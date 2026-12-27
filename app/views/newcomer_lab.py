"""Stage 6 local player comparisons and opportunity backtests."""
import json
import pandas as pd
import streamlit as st
from lib import ROOT, header, footer

header("IPL newcomers", "Who resembles this player, and how much cricket might they get?",
       eyebrow="Research · Stage 6")
folder = ROOT.parent / "stage6_newcomers"
required = ["forecasts.csv","summary.json","peers.parquet","validation.csv","opportunity_validation.csv",
            "total_validation.csv","watchlist_2027.csv"]
if not all((folder/name).is_file() for name in required):
    st.info("From T20_Analytics_App, run .venv/bin/python -m metrics.newcomer_translation after Stage 5.")
    st.stop()


@st.cache_data(max_entries=6)
def read_file(path, version):
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def read(name):
    p = folder/name
    return read_file(p,p.stat().st_mtime_ns)


def table(data, columns, decimals=2):
    st.dataframe(data[list(columns)].rename(columns=columns).round(decimals),hide_index=True,width="stretch")


meta = json.loads((folder/"summary.json").read_text())
last = meta["projection"]
labels = {"strike_rate":"Strike rate","economy":"Economy","wickets_100":"Wickets per 100 legal balls"}
totals = {"strike_rate":"runs","economy":"runs conceded","wickets_100":"wickets"}
target = st.radio("Outcome",list(labels),format_func=labels.get,horizontal=True,key="new_target")
bat = target=="strike_rate"
role = "batting" if bat else "bowling"
unit = "balls faced" if bat else "legal balls bowled"
full = read("forecasts.csv")
data = full[full.target.eq(target)&full.bcci_key]
st.caption(f"At least 60 domestic {unit} in the preceding 730 days. No earlier IPL batting or bowling in this archive. "
           "A missing appearance can reflect missing data. Only players with comparable BCCI IDs appear here.")
one,two,three = st.tabs(["Player & peers","Season tests",f"{last} prospects"])
with one:
    a,b = st.columns([1,2])
    years = sorted(data.season.unique(),reverse=True)
    year = a.selectbox("Season",years,index=years.index(2025) if 2025 in years else 0,key="new_year")
    g = data[data.season.eq(year)].copy()
    g["label"] = g.dom_player+" · "+g.player_key
    choices = sorted(g.label)
    default = "Priyansh Arya" if bat else "Prince Yadav"
    i = next((j for j,x in enumerate(choices) if x.startswith(default+" · ")),0)
    player = b.selectbox("Player",choices,index=i,key=f"new_player_{role}_{year}")
    r = g[g.label.eq(player)].iloc[0]
    style = "" if bat else f" · {r['style']}"
    bid = "" if pd.isna(r.paid) else f" · {r.team} ₹{r.paid:g} lakh on {r.bid_date}"
    st.write(f"**{r.usage}**{style} · {r.sources} · {r.dom_balls} domestic balls · "
             f"{r.pp_share:.0%} powerplay · {r.death_share:.0%} death · {r.market}{bid}")
    st.subheader(f"{labels[target]} if the player reaches 60 IPL balls")
    for col,(name,val) in zip(st.columns(4),[("Domestic",r.domestic),("Stage 5",r.stage5),
                                             ("Stage 6",r.stage6),("Actual at 60+",r.observed if r.status=="evaluated" else None)]):
        col.metric(name,"—" if val is None else f"{val:.2f}")
    st.caption(f"Stage 6 central 80% range {r.new_low80:.2f} to {r.new_high80:.2f}. "
               "Approximate season interval with the peer estimate held fixed. Lower economy is better.")
    st.subheader("Expected opportunity including zero workloads")
    for col,(name,val) in zip(st.columns(4),[("Any balls",f"{r.p_any:.1%}"),("60+ balls",f"{r.p_regular:.1%}"),
             ("Expected balls",f"{r.expected_balls:.1f}"),("Expected "+totals[target],f"{r.stage6_total:.2f}")]):
        col.metric(name,val)
    st.write(f"**{1-r.p_any:.1%}** at zero + **{r.p_short:.1%}** × {r.short_balls:.1f} short-stint balls "
             f"+ **{r.p_regular:.1%}** × {r.regular_balls:.1f} regular balls = **{r.expected_balls:.1f}** expected {unit}.")
    if pd.notna(r.actual_balls):
        st.info(f"Recorded in {year} · {r.actual_balls:.0f} {unit} · {r.observed_total:.0f} {totals[target]}. "
                "A shorter stint counts toward workload and totals only.")
    st.caption("These are probabilities of a recorded role workload. A player can appear without batting or bowling. "
               "No linked purchase may include a retention, replacement or a missing record.")
    with st.expander("What if the franchise gives this player a regular role?"):
        planned = st.slider("Assumed "+unit,60,480 if bat else 360,240 if bat else 180,step=5,key=f"new_plan_{role}")
        scenario = planned*r.stage6/(6 if target=="economy" else 100)
        st.write(f"At a fixed rate of {r.stage6:.2f}, **{planned}** balls imply **{scenario:.2f} {totals[target]}**. "
                 f"The pre-season estimate including bench risk was {r.stage6_total:.2f}.")
        st.caption("This scenario fixes workload and holds the rate constant. A change of role may also change the rate.")
    st.subheader("Eight historical comparisons")
    peers = read("peers.parquet")
    peers = peers[peers.target.eq(target)&peers.player_key.eq(r.player_key)&peers.season.eq(year)].copy()
    peers["pct"] = peers.weight*100
    table(peers,{"peer":"Player","peer_season":"Season","peer_usage":"Domestic role","peer_new":"New",
                 "distance":"Distance ↓","pct":"Weight %","peer_ipl_balls":"IPL balls","outcome":"IPL rate",
                 "season_mean":"Year mean","role_delta":"Role effect","residual":"Residual","weighted":"Contribution"})
    st.write(f"Role baseline **{r.role_base:.2f}** + weighted residual **{r.peer_shift:+.2f}** "
             f"= peer projection **{r.peer_rate:.2f}**. Blend {r.peer_weight:.1%} of that with "
             f"{1-r.peer_weight:.1%} of Stage 5 to get **{r.stage6:.2f}**.")
    with st.expander("Why these players?"):
        st.write("Earlier domestic profiles are compared on workload, phase shares and adjusted skills. "
                 "Mismatched roles and known bowling styles increase distance. Returning players receive less weight. "
                 "Each residual subtracts the earlier season's paired-player mean and the pooled role effect from the IPL rate.")
        table(peers,{"peer":"Player","peer_dom_balls":"Domestic balls","peer_pp":"Powerplay share",
                     "peer_death":"Death share","peer_dom_boundary":"Boundary / 100","peer_dom_six":"Six / 100"})
with two:
    v = read("validation.csv")
    v = v[v.target.eq(target)]
    group = st.selectbox("Domestic role",v.usage.unique(),key=f"new_group_{target}")
    v = v[v.usage.eq(group)]
    t = v[v.season.eq("Pooled")].iloc[0]
    st.subheader("Rate error at 60+ IPL balls")
    st.caption("Mean absolute error in the selected rate. Lower is better. Missing seasons have no qualifying cases."
               " Role only removes the peer residual from the blend.")
    table(v,{"season":"Season","n":"Cases","stage5_mae":"Stage 5","no_peers_mae":"Role only",
             "stage6_mae":"Stage 6","improved":"Closer","stage5_coverage":"S5 coverage","stage6_coverage":"S6 coverage"},3)
    st.write(f"Pooled error reduction **{t.gain:.3f}** · 95% player bootstrap interval **{t.low:.3f} to {t.high:.3f}**. "
             "Coverage is the share inside the central 80% range. Small samples make both estimates unstable.")
    st.write("**Workload for players who reached 60 balls**")
    table(v,{"season":"Season","n":"Cases","stage5_workload_mae":"S5 median MAE","stage6_workload_mae":"S6 mean MAE",
             "stage5_workload_rmse":"S5 median RMSE","stage6_workload_rmse":"S6 mean RMSE"})
    st.subheader(f"Opportunity across all {role} roles")
    o = read("opportunity_validation.csv")
    o = o[o.role.eq(role)&o.market.eq("All")]
    st.caption("Includes zero workloads. Stage 5 had no appearance model. The benchmark uses purchase groups. "
               "Brier measures squared error for the 60+ probability. RMSE measures ball errors. Lower is better.")
    table(o,{"season":"Season","n":"Cases","regular_cases":"60+","expected_regular":"Predicted 60+",
             "market_regular":"Market Brier","p_regular":"S6 Brier","market_rmse":"Market RMSE","p_rmse":"S6 RMSE"},4)
    st.subheader("Season totals across all roles · "+totals[target])
    tv = read("total_validation.csv")
    table(tv[tv.target.eq(target)],{"season":"Season","actual":"Recorded","expected":"Expected",
          "same_opportunities_stage5_mae":"S5 rate + S6 workload MAE","stage6_mae":"S6 MAE"},3)
with three:
    st.caption(f"Sporting data before {meta['history_end']} · auction evidence before {meta['auction_before']}. "
               "The local purchase list is incomplete. Confirm squad status and the likely XI separately.")
    q = data[data.season.eq(last)].copy()
    if st.checkbox("Only linked purchases for this season",True):
        q = q[q.market.eq("Current purchase")]
    q["team"] = q.team.where(q.market.eq("Current purchase"),"—")
    q["chance"] = 100*q.p_regular
    table(q.sort_values("expected_balls",ascending=False),{"dom_player":"Player","team":"Team","usage":"Role",
          "dom_balls":"Domestic balls","stage5":"Stage 5","stage6":"Stage 6","new_low80":"Low","new_high80":"High",
          "chance":"60+ %","expected_balls":"E[balls]","stage6_total":"E["+totals[target]+"]"})
    st.caption("Rates and 80% ranges assume 60+ balls. Expected totals include zero and short stints.")
    st.download_button("Download linked purchases · all outcomes",(folder/"watchlist_2027.csv").read_bytes(),
                       file_name="watchlist_2027.csv")
    st.download_button("Download all projections including unlinked profiles",
                       full[full.season.eq(last)].to_csv(index=False),file_name="newcomers_2027.csv")
footer()
