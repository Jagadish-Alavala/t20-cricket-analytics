import json
from pathlib import Path
import streamlit as st
from lib import balls_path, data, footer, header, tiles

header("T20 Cricket Analytics",
       "Ball-by-ball analytics for coaches, analysts and franchise decision-makers. Pick the question you have: "
       "every page uses tested numbers and says how far you can trust them.",
       eyebrow="Jagadish Alavala · cricket analytics")

has_balls = balls_path() is not None
c1, c2, c3 = st.columns(3)
with c1:
    with st.container(border=True, height="stretch"):
        st.markdown("#### :material/sports_cricket: Coach & match day")
        st.caption("How do we bowl to him? What's par at this ground? Where do fielders go? Who bats next?")
        if has_balls:
            st.page_link("views/batter_explorer.py", label="Batter explorer", icon=":material/person_search:")
            st.page_link("views/bowler_explorer.py", label="Bowler explorer", icon=":material/radar:")
            st.page_link("views/venue_brief.py", label="Venue & conditions", icon=":material/stadium:")
            st.page_link("views/match_pack.py", label="Opposition match pack", icon=":material/assignment:")
        st.page_link("views/batter_plan.py", label="Plan for a batter", icon=":material/target:")
        st.page_link("views/bowler_plan.py", label="Use a bowler", icon=":material/sports_cricket:")
        st.page_link("views/batting_order.py", label="Who bats next", icon=":material/format_list_numbered:")
with c2:
    with st.container(border=True, height="stretch"):
        st.markdown("#### :material/leaderboard: Squad & auction")
        st.caption("Who adds runs and wins across 11 leagues, including all-rounders and phase specialists?")
        st.page_link("views/player_value.py", label="Player value & all-rounders", icon=":material/leaderboard:")
        if has_balls:
            st.page_link("views/role_scout.py", label="Role & replacement scout", icon=":material/manage_search:")
        st.page_link("views/compare.py", label="Compare players", icon=":material/compare_arrows:")
with c3:
    with st.container(border=True, height="stretch"):
        st.markdown("#### :material/science: Research & trust")
        st.caption("Causal studies and out-of-sample checks behind every metric in this app.")
        st.page_link("views/impact_player.py", label="Impact Player causal study", icon=":material/query_stats:")
        st.page_link("views/methods.py", label="Methods & validation", icon=":material/verified:")

st.write("")
bat = data("batting_seasons.csv")
st.markdown("<div class='app-eyebrow'>The data</div>", unsafe_allow_html=True)
sm = json.loads((Path(__file__).parents[1] / "data" / "summary.json").read_text())  # refreshed with the data
tiles([("Men's T20 matches", f"{sm['matches']:,}", f"{sm['first_year']}–{sm['last_year']} · to {sm['latest_match']}", None, None),
       ("Deliveries", f"{sm['deliveries'] / 1e6:.2f} million", "ball by ball", None, None),
       ("Leagues", f"{bat.league.nunique()}", "IPL, BBL, Blast, CPL, T20Is…", None, None),
       ("Player-seasons rated", f"{len(bat) + len(data('bowling_seasons.csv')):,}", "batting and bowling", None, None)],
      min_w=180)
st.markdown("<div class='app-eyebrow'>How it was checked</div>", unsafe_allow_html=True)
tiles([("WPA vs the primer's tables", "r = 0.997", "IPL 2026, published reference", None, None),
       ("Win model AUC", "0.857", "out of sample, 2024", None, None),
       ("Zone edge, year to year", "r = 0.63", "batter matchups repeat", None, None),
       ("Interactive field plans", "77", "batters with enough zone data", None, None)], min_w=180)
footer()
