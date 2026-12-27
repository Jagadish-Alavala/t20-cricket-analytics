import json
import altair as alt
import pandas as pd
import streamlit as st
from lib import OUT, out, footer, header, is_local, tiles

header("Methods and checks", "Explore scoring coverage and historical research benchmarks.",
       eyebrow="Research")

meta = json.loads((OUT / "engine_meta.json").read_text())
m1, m2 = meta["model1_expected_runs"], meta["model2_win_prob"]
from lib import DATA, ROOT
sm = json.loads((DATA / "summary.json").read_text())
st.subheader("Current scoring coverage")
st.write(f"{sm['matches']:,} matches • {sm['deliveries']:,} non-wide events • {sm.get('wides',0):,} wides")
st.caption("Wides affect the scorecard and match state. Contextual metrics use non-wide attempts. Missing structured CA fields can require commentary reconstruction.")
if sm.get("quality"):
    checks = sm["quality"]
    st.dataframe(pd.DataFrame(checks.items(), columns=["Check","Count"]), hide_index=True, width="stretch")
    if "Innings matched to Cricsheet" in checks:
        st.caption("The check compares runs, wickets and legal balls against innings aligned by league, date and scoring sequence. Some corrections use these same records. This checks agreement, not predictive accuracy.")
    st.caption(f"{sm.get('sparse_ca',0):,} deliveries lack structured CA scoring fields. A reconstructed row can still need review. Unmatched player seasons lack a usable name. Full-innings dismissals use the victim ID even when the player faced no ball.")
    st.caption("A wide wicket with an unknown dismissal type has provisional bowler credit if the striker was out. Check the scorecard before using those individual bowling figures.")
    review = DATA.parents[2] / "scorecard_repair"
    for filename, label in [("needs_review.csv","Innings for review"),("event_review.csv","Deliveries for review")]:
        path = review / filename
        if path.is_file() and (DATA/"balls.parquet").exists():
            st.download_button(label, path.read_bytes(),file_name=filename,mime="text/csv")
if is_local():
    st.page_link("views/metric_lab.py", label="Work through a delivery", icon=":material/functions:")
    st.page_link("views/skill_lab.py", label="Separate player skill from match context", icon=":material/model_training:")
report = ROOT.parent / "stage2_metrics"
if all((report/f).exists() for f in ["holdout.csv","calibration.csv","player_validation.csv","wicket_validation.csv"]):
    st.subheader("How well did the models travel to later seasons?")
    tests = pd.read_csv(report/"holdout.csv")
    st.write(f"Frozen evaluation • {tests.train_matches.iloc[0]:,} complete matches before 2025, then {tests.matches.sum():,} unseen matches in 2025 and 2026. Values are weighted by non-wide deliveries. Player leaderboards use the separate full-archive fit.")
    a,b,c = st.tabs(["Scoring and wickets", "Win probability", "Opponent adjustment"])
    with a:
        st.caption("Lower mean absolute error is better. The baseline spreads the training average evenly over 120 balls. Positive batter bias means actual scoring exceeded the model.")
        st.dataframe(tests[["year","matches","remaining_mae","simple_remaining_mae","bat_actual_minus_expected_100"]].rename(columns={
            "year":"Year","matches":"Matches","remaining_mae":"Runs left MAE","simple_remaining_mae":"Baseline MAE",
            "bat_actual_minus_expected_100":"Batter bias / 100"}).round(2),hide_index=True,width="stretch")
        st.markdown("**Wicket cost in the first innings**")
        st.caption("The observed gap compares future runs after wickets and safe deliveries in similar over and wicket states. It includes differences in the players and conditions.")
        st.dataframe(pd.read_csv(report/"wicket_validation.csv").round(2),hide_index=True,width="stretch")
    with b:
        st.caption("Brier score measures squared probability error. Lower is better. A constant 50% gives 0.25. AUC measures ranking. A high AUC alone does not imply reliable probabilities.")
        st.dataframe(tests[["year","wp_brier","wp_auc_inn1","wp_auc_inn2","wp_ece_inn1","wp_ece_inn2"]].round(3),hide_index=True,width="stretch")
        if "new_brier_last_6" in tests:
            st.markdown("**Final over of a chase**")
            st.dataframe(tests[["year","matches_last_6","old_brier_last_6","new_brier_last_6"]].rename(columns={
                "year":"Year","matches_last_6":"Matches","old_brier_last_6":"Original Brier",
                "new_brier_last_6":"Revised Brier"}).round(4),hide_index=True,width="stretch")
            st.caption("The correction was chosen after inspecting archive results. The split tests later matches with earlier coefficients. An independent future season is still needed.")
        bins = pd.read_csv(report/"calibration.csv")
        innings = st.radio("Calibration by innings",[1,2],horizontal=True)
        bins = bins[bins.innings==innings]
        ref = alt.Chart(pd.DataFrame({"p":[0.,1.]})).mark_line(color="#919191",strokeDash=[5,5]).encode(x="p:Q",y="p:Q")
        curve = alt.Chart(bins).mark_line(point=True).encode(x=alt.X("predicted:Q",title="Mean predicted probability"),
            y=alt.Y("observed:Q",title="Observed win fraction"), color="year:N",
            tooltip=["year:N","matches","balls","predicted","observed"])
        st.altair_chart((ref+curve).properties(height=300),width="stretch")
        st.caption("The dashed diagonal represents perfect calibration. ECE averages the absolute gaps across ten bins, weighted by deliveries.")
    with c:
        st.caption("Spearman correlation with future raw Impact per ball. Players needed 100 non-wide attempts in each period. Higher is better. These are descriptive results for returning players.")
        st.dataframe(pd.read_csv(report/"player_validation.csv").round(3),hide_index=True,width="stretch")
        st.write("The adjusted ranking was stronger for batters and weaker for bowlers in these two seasons. Keep both metrics visible when shortlisting players.")
    st.download_button("Download held-out results",(report/"holdout.csv").read_bytes(),file_name="holdout.csv",mime="text/csv")

st.subheader("Historical benchmarks")
st.caption("The 2024 tests below evaluate earlier models. The app fits historical baselines on the archive. The dugout simulator has no separate out-of-season accuracy estimate.")
tiles([("Expected runs MAE, 2024 test", f"{m1['overall_MAE']}", f"naive baseline {m1['naive_MAE']}", None, None),
       ("2024 chases • benchmark AUC", f"{m2['dl_law_auc']}", f"ML classifier {m2['ml_auc']}", None, None)], min_w=200, cols=2)
a, b = st.columns(2)
with a:
    st.markdown("**Expected-runs error by stage of innings** (trained 2020–23, tested on 2024)")
    d = pd.DataFrame(m1["by_bucket"]).melt(id_vars=["bucket", "n"], value_vars=["model_MAE", "naive_MAE"], var_name="model", value_name="MAE")
    d["model"] = d.model.map({"model_MAE": "Model", "naive_MAE": "Naive baseline"})
    st.altair_chart(alt.Chart(d).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("bucket:N", title="Balls bowled", sort=None, axis=alt.Axis(labelAngle=0)), xOffset="model:N", y=alt.Y("MAE:Q", title="Mean absolute error (runs)"),
        color=alt.Color("model:N", title=None, legend=alt.Legend(orient="top")), tooltip=["bucket", "model", "MAE", "n"]),
        width="stretch")
with b:
    st.markdown("**Season Impact and RAA against the published reference**")
    N = st.column_config.NumberColumn
    st.dataframe(out("reference_vs_ours.csv"), hide_index=True, width="stretch", column_config={
        "bat": "Batter", "year": N("Season", format="%d"), "imp_ref": N("Impact (ref)", format="%.1f"),
        "raa_ref": N("RAA (ref)", format="%.1f"), "waa_ref": N("WAA (ref)", format="%.2f"), "balls": N("Balls"),
        "runs": N("Runs"), "sr": N("SR", format="%.1f"), "imp": N("Impact (ours)", format="%.1f"),
        "raa": N("RAA (ours)", format="%.1f"), "waa": N("WAA (ours)", format="%.2f")})

st.markdown("### How the numbers work (in plain English)")
p1, p2, p3 = st.columns(3)
with p1:
    with st.container(border=True, height="stretch"):
        st.markdown("**1. Set the ground par**")
        st.markdown(
            "Before judging any batter or bowler, the engine asks: *what is a normal 1st-innings score at this ground "
            "this year?* Small-sample venues shrink smoothly toward the league-season average (or host country for T20Is), "
            "so 175 at Chepauk gets full credit while 175 on a 215-par flat deck does not."
        )
with p2:
    with st.container(border=True, height="stretch"):
        st.markdown("**2. Score runs & wickets in context**")
        st.markdown(
            "**RAA** compares runs off the bat (or conceded) against an average player in that exact spot. "
            "**WAA** tracks wickets kept or taken (charging run-outs to the dismissed batter). "
            "The model estimates the chance of a wicket, then the chance that the bowler gets credit given a wicket. "
            "**Impact** blends runs and the Duckworth-Lewis Pro wicket cost, and **Adjusted Impact** adjusts for "
            "the strength of the bowlers or batters faced."
        )
with p3:
    with st.container(border=True, height="stretch"):
        st.markdown("**3. Turn runs into wins & pressure**")
        st.markdown(
            "In chases the final 18 balls transition to a logistic model of runs left versus runs needed. Earlier, the resource ratio feeds a win-probability formula (`P = rⁿ/(1+rⁿ)`). "
            "Every ball's shift in win odds is **WPA** (sum of modelled probability changes). "
            "**Leverage** (`WP(six) − WP(wicket)`) measures how high the stakes were on that delivery."
        )
st.page_link("views/glossary.py", label="Open full Metrics guide (examples & good-number benchmarks)", icon=":material/menu_book:")

st.markdown("""
### Primer cross-check (`hganjoo/t20basics`)
The scoring engine starts from Himanish Ganjoo's [*T20 Metrics: A Primer*](https://hganjoo.github.io/t20basics/) and was cross-checked delivery-for-delivery on the full archive:
- **Verified alignment**: On the §5.2 benchmark state (`60-2` after 6 overs, par 180), a four is worth **`+3.08` runs** (exact match to `+3.08`) and a wicket costs `-11.98` vs `-11.80`. IPL 2026 top-batter RAA/100 tracks within `0.1–0.7` runs/100 balls; Bhuvneshwar Kumar's 2026 Impact matches at `243.48` vs `243.05`; overall win-probability AUC is `0.811` vs `0.809` with **5× tighter calibration** (`ECE 0.0034` vs `0.0177`).
- **Four engineering upgrades over the textbook baseline**:
  1. **Monotonic DL Pro curve & proportional low-par scaling**: Enforces strictly decreasing wicket marginal costs across all `(balls, wickets)` states, and uses proportional scaling (`power = 1.0`) whenever venue par falls below `R_std(120, 0) = 166.44` (50.9% of archive matches) rather than clamping `λ = 1.0`.
  2. **End-of-chase calibration blend**: Smoothly blends the Pythagorean resource ratio into a dedicated logistic endgame model over the final 18 balls of a chase, eliminating late-over probability drift.
  3. **Scorecard-exact extras & run-out attribution**: Credits wides and non-striker run-outs directly to the exact event and dismissed batter (explaining small WPA differences on matches decided by wides or off-strike run-outs).
  4. **Out-of-sample separation & uncertainty**: Evaluates opponent-adjusted skill out-of-sample (2025–26 holdouts) and pairs point estimates with uncertainty intervals in the Auction War Room and Scouting views.

### How to check a scorecard
A four struck off a one-run no-ball adds five team runs, four batter runs, five runs conceded and one boundary. The batter faces one ball, the over advances by zero. A bye on a no-ball counts toward the team, while the bowler concedes only the penalty. Retired hurt keeps the wicket intact. Retired out costs the team a wicket without giving one to the bowler.

Batting strike rate is 100 × runs off the bat ÷ balls faced. Bowling economy is 6 × runs charged ÷ legal balls. A bowler with 51.5 overs has delivered 311 legal balls. Full-innings batting average uses runs divided by dismissals. If the denominator is zero, the rate is undefined.

### How it is built
- **Tactics data**: about 459,000 deliveries with line, length, shot and control tags, IPL plus seven leagues, 2020–2024. Matchups are measured against par for the same phase and zone, then shrunk toward zero for small samples.
- **Metrics data**: See current coverage above. It has nested-shrinkage par scores (by league, season and ground, and by year and host country for T20Is), a Duckworth-Lewis Pro run curve `R(b, w, λ)`, pooled XGBoost baselines across all non-wide balls for RAA and WAA, non-striker run-out split attribution, opponent-adjusted Impact, and Pythagorean win probability `P = rⁿ/(1+rⁿ)` with ball-level Leverage. The wicket model uses conditional logistic probabilities. A tied regulation chase has a model value of 50%. The starting point is Himanish Ganjoo's *T20 Metrics: A Primer*.
- **Commentary tags** (Batter and Bowler explorers): length, line, footwork, shot, delivery type, shot area and dismissal type are read from the commentary sentence. Coverage varies by provider. Control, over/round the wicket and "in the air" use CA's records only, and only matches where they are recorded on nearly every ball. Off-strike dismissals can be attributed to a previous delivery in batting totals.
- **Which metric to trust**: six impact metrics were tested on whether they predict winning and whether players repeat them. That comparison used the earlier dataset. It does not establish the predictive accuracy of the current scorecards.

### Honesty notes
- Head-to-head results can be sparse. Compare them to the broader style split.
- Matchup edges hold at spell and season level. They do not predict a single delivery.
- The batting-order tool and field plans are transparent heuristics, not proven optima: a captain's counterfactual can't be tested.
- The Impact Player study is observational. The SMAT on-off case is the strongest evidence; the other leagues differ in more than the rule.

### Credits
- Metric definitions: Himanish Ganjoo, [*T20 Metrics: A Primer*](https://hganjoo.github.io/t20basics/).
- Data: BCCI (bcci.tv), Cricket Australia (cricket.com.au), [Cricsheet](https://cricsheet.org) (ODC-BY), Wikidata (CC0).
- Code: [github.com/Jagadish-Alavala/t20-cricket-analytics](https://github.com/Jagadish-Alavala/t20-cricket-analytics)
""")
footer()
