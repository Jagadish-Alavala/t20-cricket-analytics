"""Walk through a real event in the local derived database."""
import os
import sqlite3
from pathlib import Path
import pandas as pd
import streamlit as st
from lib import ROOT, header, footer

header("Delivery walkthrough", "Recalculate a ball from the score before it, then inspect the whole innings.", eyebrow="Research")
db = Path(os.environ.get("CRICKET_DB",ROOT.parent/"bcci_commentary/cricket.db")).resolve()
if not db.is_file():
    st.info("This walkthrough needs your local cricket database.")
    st.stop()


@st.cache_data(max_entries=8)
def query(path, modified, sql, args=()):
    with sqlite3.connect(path.as_uri()+"?mode=ro",uri=True) as con:
        return pd.read_sql(sql,con,params=args)


def read(sql,*args):
    return query(db,db.stat().st_mtime_ns,sql,args)


examples = {
    "Bumrah dismisses Jansen · 2024 final": ("0aaa903c-1b4e-4647-b739-bdfa695798f4",2,109),
    "Rinku Singh · last five sixes": ("a955a189-b359-4fcd-972f-04ceb7af3a11",2,123),
    "Rajapaksa retires hurt · IPL 2023": ("5d32dd93-2247-4a1c-90f8-bbd32794be29",1,64),
    "Non-striker run-out · IPL 2010": ("CS:419141",2,125),
    "Winning wide · IPL 2012": ("367717e0-6c93-4a47-af1b-a4f5aa29aa1b",2,117),
}
lesson = st.selectbox("Example",[*examples,"Browse the archive"])
if lesson in examples:
    mid,inn,seq = examples[lesson]
else:
    fixtures = read("""SELECT p.match_id,p.league,p.year,p.start_date,m.team1,m.team2
             FROM t20_par p LEFT JOIN matches m USING(match_id) ORDER BY p.start_date DESC""")
    a,b = st.columns(2)
    league = a.selectbox("Competition",sorted(fixtures.league.unique()))
    fixtures = fixtures[fixtures.league==league]
    season = b.selectbox("Season",sorted(fixtures.year.unique(),reverse=True))
    names = {r.match_id:f"{r.start_date} · {r.team1} v {r.team2} · {r.match_id[:8]}"
             for r in fixtures[fixtures.year==season].itertuples()}
    mid = st.selectbox("Match",list(names),format_func=names.get)
    inn,seq = None,None

match = read("SELECT * FROM t20_events WHERE match_id=? ORDER BY innings,seq",mid)
if match.empty:
    st.warning("This example is missing from this database. Choose another match.")
    st.stop()
if inn is None:
    inn = st.radio("Innings",match.innings.unique().tolist(),horizontal=True)
d = match[match.innings==inn].copy()
labels = {r.seq:f"#{r.seq}   ·   {r.balls_before//6}.{r.balls_before%6} completed   ·   {r.bowler} to {r.batter_name}   ·   {r.runs} runs"
          + ("   ·   wide" if r.wide else "   ·   no-ball" if not r.legal else "")
          + ("   ·   wicket" if r.is_wicket else "") for r in d.itertuples()}
pick = st.selectbox("Delivery",list(labels),index=list(labels).index(seq) if seq in labels else 0,format_func=labels.get)
r = d.loc[d.seq==pick].iloc[0]
st.subheader(f"{r.batting_team}  {r.score_before}/{r.wkts_before}  →  {r.score_before+r.runs}/{r.wkts_before+r.is_wicket}")
st.caption(f"{r.start_date} · {r.venue} · {int(r.balls_left)} legal balls left before this event · " +
           (f"Target {r.target:.0f}" if inn==2 else f"Ground par {r.par:.1f}"))
if r.sparse_ca:
    st.warning("The source has incomplete scoring fields for this delivery.")
if r.event_kind=="retired hurt":
    st.info("Retired hurt costs no wicket. Only the runs and the ball used affect the projected score.")
if not r.wp_valid:
    st.warning("This innings has a conflict in its target or legal-ball limit. Win probability is unavailable.")

st.markdown("#### 1. Compare with a typical delivery")
if r.wide:
    st.write("The wide changes the team score without using a legal ball. The player models exclude wides.")
else:
    a,b=st.columns(2)
    a.metric("Batter RAA",f"{r.raa:+.3f}")
    a.write(f"{r.bat_runs} off the bat − {r.exp_bat:.3f} expected")
    b.metric("Bowler RAA",f"{-r.raa_runs:+.3f}")
    b.write(f"{r.exp_runs:.3f} expected charge − {r.conceded} conceded")
    striker_out = int(r.is_wicket and (pd.isna(r.out_key) or r.out_key==r.batter_key))
    a.metric("Striker WAA",f"{r.exp_wkts-striker_out:+.3f}")
    a.write(f"{r.exp_wkts:.3f} expected wicket − {striker_out} striker dismissal")
    b.metric("Bowler WAA",f"{r.bowler_wkt-r.exp_bowler_wkt:+.3f}")
    b.write(f"{r.bowler_wkt} credited − {r.exp_bowler_wkt:.3f} expected")
    if r.is_wicket and not striker_out:
        st.caption(f"The dismissal and wicket loss go to the non-striker ({r.out_key}). Their WAA falls by 1.")
    st.caption("Expected runs and wicket probabilities use balls left, wickets down, par or target, and innings. These archive estimates use the full dataset.")

st.markdown("#### 2. Separate ball cost from wicket cost")
safe = r.remaining_after + r.is_wicket*r.wicket_value
st.write(f"Before this delivery the resource curve estimated **{r.remaining_before:.3f} runs left**. With the same ball cost and no wicket it estimates **{safe:.3f}**. Losing a wicket instead costs **{r.wicket_value:.3f}** runs.")
st.write(f"Team Impact = {r.runs} team runs + {r.remaining_after:.3f} remaining − {r.remaining_before:.3f} before = **{r.impact:+.3f} runs**.")
if not r.wide:
    own = r.impact-r.wkt_impact
    st.write(f"Striker Impact {own:+.3f} plus opponent adjustment {r.adj_bat-own:+.3f} gives **{r.adj_bat:+.3f}**. Bowler Impact {-r.bowl_impact:+.3f} plus adjustment {r.adj_bowl+r.bowl_impact:+.3f} gives **{r.adj_bowl:+.3f}**.")
    if r.is_wicket>r.bowler_wkt:
        st.caption("The bowler gets no wicket bonus here. Their contribution uses the no-wicket outcome at the same score.")

st.markdown("#### 3. Measure the swing in win probability")
if r.wp_valid:
    st.write(f"Batting team WPA = {r.wp_after:.2%} − {r.wp_before:.2%} = **{100*r.wpa:+.2f} percentage points**.")
    if not r.wide:
        st.write(f"Striker {100*(r.wpa-r.wkt_wpa):+.2f} points · Bowler {100*r.bowler_wpa:+.2f} points")
    st.caption("The model compares projected runs with par or the runs required. A completed tied chase is worth 50%. In a chase, a logistic correction phases in from 18 balls left and fully replaces the ratio in the final over.")
    st.line_chart(d.set_index("seq").wp_after.mul(100).rename("Batting win probability (%)"),height=210)
else:
    st.write("No probability change is assigned to this event.")

st.markdown("#### 4. Check nearby events")
st.dataframe(d.loc[d.seq.between(pick-5,pick+2),["seq","batter_name","bowler","runs","legal","is_wicket","raa","wicket_value","impact","wp_before","wp_after","wpa"]].round(4),hide_index=True,width="stretch")
st.download_button("Download innings calculations",d.to_csv(index=False),file_name=f"{mid}_{inn}_metrics.csv",mime="text/csv")
st.caption("In the export, impact and wpa belong to the batting team, raa_runs is excess runs conceded, and waa is the team wicket residual before victim attribution.")
footer()
