import streamlit as st
from lib import style, balls_path

st.set_page_config(page_title="T20 Cricket Analytics", page_icon="🏏", layout="wide")
style()

has_balls = balls_path() is not None

pages = {
    "": [st.Page("views/home.py", title="Home", icon=":material/home:", default=True)],
    "Match day": [
        st.Page("views/batter_plan.py", title="Plan for a batter", icon=":material/target:"),
        st.Page("views/bowler_plan.py", title="Use a bowler", icon=":material/sports_cricket:"),
        st.Page("views/batting_order.py", title="Who bats next", icon=":material/format_list_numbered:"),
    ],
    "Squad and auction": [
        st.Page("views/player_value.py", title="Player value", icon=":material/leaderboard:"),
        st.Page("views/compare.py", title="Compare players", icon=":material/compare_arrows:"),
    ],
    "Research": [
        st.Page("views/impact_player.py", title="Impact Player study", icon=":material/query_stats:"),
        st.Page("views/methods.py", title="Methods & validation", icon=":material/verified:"),
    ],
}

if has_balls:  # local build, or the release-file copy on the live app
    pages["Explorers"] = [
        st.Page("views/batter_explorer.py", title="Batter explorer", icon=":material/person_search:"),
        st.Page("views/bowler_explorer.py", title="Bowler explorer", icon=":material/radar:"),
    ]
    pages["Match day"] = [
        st.Page("views/venue_brief.py", title="Venue & conditions", icon=":material/stadium:"),
        st.Page("views/match_pack.py", title="Opposition match pack", icon=":material/assignment:"),
        *pages["Match day"],
    ]
    pages["Squad and auction"] = [
        pages["Squad and auction"][0],
        st.Page("views/role_scout.py", title="Role & replacement scout", icon=":material/manage_search:"),
        pages["Squad and auction"][1],
    ]
    pages = {k: pages[k] for k in ["", "Explorers", "Match day", "Squad and auction", "Research"]}

st.navigation(pages).run()
