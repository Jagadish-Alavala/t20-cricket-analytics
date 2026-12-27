import json
from lib import DATA
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from lib import BLUE, ORANGE, footer, header, local_par_table, norm_venue_series, pillar_csv, tiles

params = json.loads((DATA / "summary.json").read_text()).get("parameters")
if not params:
    st.info("Refresh scoring parameters before using the simulator.")
    st.stop()
DL_P = [params[f"p{i}"] for i in range(9)]
PYTH_N = params["exponent"]
FINISH = (params["close_intercept"],params["close_slope"]) if "close_slope" in params else None


from metric_math import remaining as dl_remaining, probability


def dl_r(b, w, lam=1.0):
    return dl_remaining(DL_P, b, w, lam)


def solve_lam(par_score):
    r_std = float(dl_r(120, 0, 1.0))
    if par_score <= r_std:
        return max(0.5, float(par_score) / max(r_std, 1.0))
    lo, hi = 1.0, 3.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if float(dl_r(120, 0, mid)) > par_score:
            hi = mid
        else:
            lo = mid
    return lo


def win_prob(innings, score, balls_left, wkts, par_score, target):
    lam = solve_lam(par_score)
    full = float(dl_r(120, 0, lam))
    rem = float(dl_r(balls_left, wkts, lam))
    wp = probability(PYTH_N, innings, score, rem, full, target, balls_left, wkts, FINISH)
    return float(wp), score if innings == 2 and target <= score else score + rem


header(
    "Dugout win-probability & par simulator",
    "Live 20-over scenario engine using the calibrated DL Pro resource curve (proportional low-par scaling below baseline) and late-chase logistic blend over the final 18 balls.",
    eyebrow="Match Day & Tactics · In-game dugout",
)

par_df = local_par_table()
venue_pars = {}
if len(par_df):
    par_df = par_df.assign(venue_n=norm_venue_series(par_df["venue"]))
    latest_v = par_df.sort_values("start_date").groupby("venue_n", as_index=False).last()
    venue_pars = dict(zip(latest_v["venue_n"], latest_v["par"].round(0)))
else:
    # Hosted Cloud fallback: use calibrated IPL 2022-26 venue par profiles
    v_prof = pillar_csv("p2", "venue_dew_profiles_2022_2026.csv")
    venue_pars = dict(zip(v_prof["venue_short"], v_prof["par_1st_total"].round(0)))

c1, c2, c3 = st.columns([1.8, 1.0, 1.2])
v_opts = ["Custom par"] + sorted(venue_pars.keys())
default_v = next((v for v in v_opts if "Wankhede" in v), v_opts[0])
venue_pick = c1.selectbox("Venue (auto-sets latest ground par)", v_opts, index=v_opts.index(default_v))
default_par = int(np.clip(venue_pars.get(venue_pick, 178),120,260))
inns = c2.radio("Innings", [1, 2], horizontal=True, format_func=lambda i: ("1st (Setting)", "2nd (Chasing)")[i - 1])
par_score = c3.number_input("Ground par (1st innings)", 120, 260, default_par, 2)

s1, s2, s3, s4, s5 = st.columns(5)
ov_int = s1.slider("Completed overs", 0, 19, 12)
ball_in_ov = s2.slider("Balls in current over", 0, 5, 0)
score = s3.number_input("Current score", 0, 350, 108, 1)
wkts = s4.slider("Wickets lost", 0, 9, 3)
target = s5.number_input("Target (2nd inns)", 50, 350, int(par_score) + 10, 1, disabled=(inns == 1))

if inns == 2 and score >= target:
    st.success("Target reached. Chase complete.")
    st.stop()

balls_bowled = ov_int * 6 + ball_in_ov
balls_left = max(120 - balls_bowled, 0)

lam = solve_lam(par_score)
full_res = float(dl_r(120.0, 0.0, lam))
if par_score < full_res - 0.01:
    st.caption(f"The fitted curve uses a floor of {full_res:.1f} runs. Lower par inputs give the same win probability.")
rem_res = float(dl_r(balls_left, wkts, lam))
cost = float(dl_r(balls_left-1,wkts,lam) - dl_r(balls_left-1,wkts+1,lam))
st.caption(f"Cost of a wicket on the next legal delivery • {cost:.2f} projected runs at the same balls remaining.")
res_pct = 100.0 * rem_res / max(full_res, 1.0)

wp_now, proj = win_prob(inns, score, balls_left, wkts, par_score, target)
wp_six, _ = win_prob(inns, score + 6, max(balls_left - 1, 0), wkts, par_score, target)
wp_dot, _ = win_prob(inns, score, max(balls_left - 1, 0), wkts, par_score, target)
wp_wkt, _ = win_prob(inns, score, max(balls_left - 1, 0), min(wkts + 1, 10), par_score, target)
lev_pct = 100.0 * (wp_six - wp_wkt)

curr_rpo = 6.0 * score / max(balls_bowled, 1) if balls_bowled > 0 else 0.0
if inns == 1:
    par_at_stage = full_res - rem_res
    tiles([
        ("Batting team Win Prob", f"{100 * wp_now:.1f}%", f"vs ground par {par_score:.0f}", None, None),
        ("Projected final total", f"{proj:.0f}", f"{proj - par_score:+.0f} vs par ({res_pct:.1f}% resources left)", None, None),
        ("Par score at this stage", f"{par_at_stage:.0f}", f"currently {score - par_at_stage:+.0f} ahead/behind", None, None),
        ("Ball leverage (6 vs Wkt)", f"{lev_pct:.1f} pts", f"Six → {100*wp_six:.1f}% · Wkt → {100*wp_wkt:.1f}%", None, None),
    ], min_w=170)
else:
    need = max(target - score, 0)
    req_rpo = 6.0 * need / max(balls_left, 1) if balls_left > 0 else np.inf
    par_chase_score = target - 1 - rem_res
    tiles([
        ("Chasing team Win Prob", f"{100 * wp_now:.1f}%", f"target {target} ({need} needed off {balls_left}b)", None, None),
        ("Required vs Current RPO", f"{req_rpo:.2f} / {curr_rpo:.2f}", f"DL par chase score now: {par_chase_score:.0f}", None, None),
        ("Resources remaining", f"{res_pct:.1f}%", f"DL expected runs left: {rem_res:.1f}", None, None),
        ("Ball leverage (6 vs Wkt)", f"{lev_pct:.1f} pts", f"Six → {100*wp_six:.1f}% · Wkt → {100*wp_wkt:.1f}%", None, None),
    ], min_w=170)

a, b = st.columns(2)
with a:
    st.markdown("**Win probability sensitivity by wickets lost**")
    w_rows = []
    for w_i in range(0, 10):
        wp_i, proj_i = win_prob(inns, score, balls_left, w_i, par_score, target)
        w_rows.append({"Wickets": w_i, "Win Prob %": round(100 * wp_i, 1), "Projected score": round(proj_i, 1), "Current": w_i == wkts})
    w_df = pd.DataFrame(w_rows)
    st.altair_chart(
        alt.Chart(w_df).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("Wickets:O", title="Wickets down"),
            y=alt.Y("Win Prob %:Q", scale=alt.Scale(domain=[0, 100])),
            color=alt.condition(alt.datum.Current, alt.value(ORANGE), alt.value(BLUE)),
            tooltip=["Wickets", "Win Prob %", "Projected score"],
        ).properties(height=280),
        width="stretch",
    )
with b:
    st.markdown("**Next-ball outcome impact on Win Probability**")
    out_rows = pd.DataFrame([
        {"Outcome": "Six (+6)", "Win Prob %": round(100 * wp_six, 1)},
        {"Outcome": "Four (+4)", "Win Prob %": round(100 * win_prob(inns, score + 4, max(balls_left - 1, 0), wkts, par_score, target)[0], 1)},
        {"Outcome": "Single (+1)", "Win Prob %": round(100 * win_prob(inns, score + 1, max(balls_left - 1, 0), wkts, par_score, target)[0], 1)},
        {"Outcome": "Dot (0)", "Win Prob %": round(100 * wp_dot, 1)},
        {"Outcome": "Wicket (W)", "Win Prob %": round(100 * wp_wkt, 1)},
    ])
    outcomes = [wp_six, win_prob(inns,score+4,balls_left-1,wkts,par_score,target)[0],
                win_prob(inns,score+1,balls_left-1,wkts,par_score,target)[0], wp_dot, wp_wkt]
    out_rows["Delta vs Now"] = 100 * (np.array(outcomes) - wp_now)
    st.dataframe(
        out_rows, hide_index=True, width="stretch",
        column_config={"Win Prob %": st.column_config.NumberColumn(format="%.1f%%"),
                       "Delta vs Now": st.column_config.NumberColumn(format="%+.1f pts")},
    )

footer()
