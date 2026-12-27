import streamlit as st
from lib import balls_path, is_local, style

st.set_page_config(page_title="T20 Cricket Analytics", page_icon="🏏", layout="wide")
style()

has_balls = balls_path() is not None
local_only = is_local()

pages = {
    "": [
        st.Page("views/home.py", title="Home", icon=":material/home:", default=True),
        st.Page("views/glossary.py", title="Metrics guide", icon=":material/menu_book:"),
    ],
    "GM & Auction": [
        st.Page("views/auction_war_room.py", title="Auction war room", icon=":material/gavel:"),
        st.Page("views/player_value.py", title="Player value", icon=":material/leaderboard:"),
        *([st.Page("views/role_scout.py", title="Role & replacement scout", icon=":material/manage_search:")] if has_balls else []),
        st.Page("views/compare.py", title="Compare players", icon=":material/compare_arrows:"),
        st.Page("views/wpl_scouting.py", title="WPL scouting watchlist", icon=":material/workspace_premium:"),
    ],
    "Match Day & Tactics": [
        st.Page("views/tactical_milp.py", title="Tactical MILP & Home-7", icon=":material/schema:"),
        *([
            st.Page("views/match_pack.py", title="Opposition match pack", icon=":material/assignment:"),
            st.Page("views/venue_brief.py", title="Venue & conditions", icon=":material/stadium:"),
            st.Page("views/bowling_rotation.py", title="20-over bowling planner", icon=":material/timeline:"),
        ] if has_balls else []),
        st.Page("views/post_match_review.py", title="Post-match review card", icon=":material/fact_check:"),
        st.Page("views/dugout_sim.py", title="Dugout win-prob & par", icon=":material/speed:"),
    ],
    "Tactical Sandbox (2020–24)": [
        st.Page("views/batter_plan.py", title="Plan for a batter", icon=":material/target:"),
        st.Page("views/bowler_plan.py", title="Use a bowler", icon=":material/sports_cricket:"),
        st.Page("views/batting_order.py", title="Who bats next", icon=":material/format_list_numbered:"),
    ],
    "Research & Validation": [
        st.Page("views/impact_player.py", title="Impact Player study", icon=":material/query_stats:"),
        st.Page("views/methods.py", title="Methods & validation", icon=":material/verified:"),
    ],
}

if has_balls:  # local build, or the release-file copy on the live app
    pages["Explorers"] = [
        st.Page("views/batter_explorer.py", title="Batter explorer", icon=":material/person_search:"),
        st.Page("views/bowler_explorer.py", title="Bowler explorer", icon=":material/radar:"),
        st.Page("views/stat_builder.py", title="Stat builder", icon=":material/tune:"),
    ]

if local_only:
    pages["Local workbench"] = [
        st.Page("views/teams.py", title="Team profiles & phases", icon=":material/groups:"),
        st.Page("views/form_guide.py", title="Form guide", icon=":material/trending_up:"),
    ]
    pages["Research & Validation"] = [
        st.Page("views/replacement_lab.py", title="Global replacement finder", icon=":material/person_search:"),
        st.Page("views/global_lab.py", title="Global T20 translation", icon=":material/public:"),
        st.Page("views/newcomer_lab.py", title="IPL newcomers", icon=":material/person_search:"),
        st.Page("views/bayesian_lab.py", title="Bayesian projections", icon=":material/ssid_chart:"),
        st.Page("views/translation_lab.py", title="Domestic to IPL", icon=":material/sports_cricket:"),
        st.Page("views/skill_lab.py", title="Player skill", icon=":material/model_training:"),
        st.Page("views/metric_lab.py", title="Delivery walkthrough", icon=":material/functions:"),
        *pages["Research & Validation"],
    ]
    order = [k for k in ["", "GM & Auction", "Match Day & Tactics", "Explorers", "Tactical Sandbox (2020–24)", "Local workbench", "Research & Validation"] if k in pages]
else:
    # SQLite-dependent local workbench and lab pages stay hidden on the hosted app.
    order = [k for k in ["", "GM & Auction", "Match Day & Tactics", "Explorers", "Tactical Sandbox (2020–24)", "Research & Validation"] if k in pages]

st.navigation({k: pages[k] for k in order}).run()
