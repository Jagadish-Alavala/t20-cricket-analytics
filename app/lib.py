"""Shared loaders and the matchup / batting-order logic used by the app.

The app reads only the derived tables in outputs/ and app/data/, so it runs without any raw data.
The scoring in `recommend` follows tactics/order_optimizer_v2.py.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
OUT, DATA = ROOT / "outputs", Path(__file__).parent / "data"
PHASES = {"PP": "Powerplay (1-6)", "MID": "Middle (7-15)", "DEATH": "Death (16-20)"}
PHASE_ORDER = list(PHASES)
ZONE_LENGTHS = ["YORKER", "FULL", "GOOD_LENGTH", "SHORT_OF_A_GOOD_LENGTH", "SHORT"]  # tactics tables (2020-24 data)
NICE = lambda s: str(s).replace("_", " ").title()

# ---------------------------------------------------------------- one visual system (Clean Light Mode, see .streamlit/config.toml)
BLUE, ORANGE = "#1d4ed8", "#d97706"          # categorical slots 1-2: pace / spin, or series 1 / series 2
INK, INK2, MUTED = "#0f172a", "#334155", "#64748b"
SURFACE, LINE_C, GRID = "#f8fafc", "#e2e8f0", "#cbd5e1"
GOOD, WARN, BAD = "#15803d", "#b45309", "#b91c1c"   # status only (with a label), never a series colour
PACE_SPIN = {"domain": ["pace", "spin"], "range": [BLUE, ORANGE]}
SEQ = ["#dbeafe", "#1d4ed8"]                  # one-hue blue ramp for magnitudes
DIV_MID = "#f1f5f9"                           # neutral light-slate midpoint for diverging scales

CSS = f"""
<style>
.block-container {{padding-top: 1.8rem; padding-bottom: 3rem; max-width: 1520px;}}
h1 {{font-size: 2.0rem !important; letter-spacing: -0.02em; color: {INK}; margin-bottom: 0.25rem;}}
h2, h3 {{color: {INK}; letter-spacing: -0.015em;}}
.app-sub {{color: {INK2}; font-size: 0.98rem; margin: -0.35rem 0 1.15rem 0; max-width: 72rem; line-height: 1.5;}}
.app-eyebrow {{color: {BLUE}; font-size: .72rem; font-weight: 700; letter-spacing: .09em; text-transform: uppercase; margin-bottom: .18rem;}}
.sec-head {{margin: 1.5rem 0 0.55rem 0; padding-bottom: 0.35rem; border-bottom: 2px solid {LINE_C};
            display: flex; align-items: baseline; justify-content: space-between; gap: 12px;}}
.sec-head h3 {{margin: 0; font-size: 1.15rem; font-weight: 700; color: {INK};}}
.sec-head span {{font-size: 0.82rem; color: {MUTED};}}
.tiles {{display: grid; gap: 10px; margin: 6px 0 18px;}}
.tile {{background: {SURFACE}; border: 1px solid {LINE_C}; border-top: 3px solid {BLUE};
        border-radius: 8px; padding: 11px 14px; box-shadow: 0 1px 2px rgba(15,23,42,.04);}}
.tile .l {{color: {MUTED}; font-size: .69rem; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; line-height: 1.3;
          min-height: 1.6em;}}
.tile .v {{color: {INK}; font-size: 1.48rem; font-weight: 750; line-height: 1.25; white-space: nowrap; margin-top: 2px;}}
.tile .s {{color: {INK2}; font-size: .78rem; margin-top: 2px;}}
.stTabs [data-baseweb="tab-list"] {{gap: 0.5rem; border-bottom: 1px solid {LINE_C};}}
.stTabs [data-baseweb="tab"] {{font-weight: 600; padding: 8px 14px; border-radius: 6px 6px 0 0;}}
[data-testid="stCaptionContainer"] {{color: {MUTED};}}
[data-testid="stMetric"] {{background: {SURFACE}; border: 1px solid {LINE_C}; border-radius: 8px; padding: 10px 14px;}}
</style>
"""


def section_head(title, note=""):
    """Clean horizontal section divider with subtle subtitle for open vertical dashboards."""
    from html import escape
    n_html = f"<span>{escape(note)}</span>" if note else ""
    st.markdown(f"<div class='sec-head'><h3>{escape(title)}</h3>{n_html}</div>", unsafe_allow_html=True)


def style():
    """Global CSS; called once from the entry point so every page shares it."""
    st.markdown(CSS, unsafe_allow_html=True)


def header(title, sub=None, eyebrow=None):
    """Page title with an optional eyebrow and one-line subtitle."""
    if eyebrow:
        st.markdown(f"<div class='app-eyebrow'>{eyebrow}</div>", unsafe_allow_html=True)
    st.title(title, anchor=False)
    if sub:
        st.markdown(f"<div class='app-sub'>{sub}</div>", unsafe_allow_html=True)


@st.cache_data
def out(name):
    return pd.read_csv(OUT / name)


@st.cache_data(max_entries=40)
def _csv(path, mtime):  # mtime is part of the cache key: a refreshed file is read again, no restart needed
    return pd.read_csv(path)


def data(name):
    p = DATA / name
    return _csv(p, p.stat().st_mtime)


def pillar_csv(subdir, name):
    p = DATA / "pillars" / subdir / name
    return _csv(p, p.stat().st_mtime)


@st.cache_data
def field_tool_html():
    return (OUT / "field_setting_tool.html").read_text()


@st.cache_data
def story_html():
    return (ROOT / "stories" / "impact_player.html").read_text()


def batters():
    names = set(out("matchup_batter_vs_kind.csv").bat) | set(out("zone_batter_length.csv").bat)
    return sorted(names)


def bowler_kind():
    m = out("zone_bowler_length_mix.csv")
    return m.groupby("bowl")["kind"].agg(lambda s: s.mode().iloc[0]).to_dict()


def _val(df, a, b):
    try:
        v = df.loc[a, b]
        return float(v) if pd.notna(v) else 0.0
    except KeyError:
        return 0.0


@st.cache_data
def _tables():
    mk = out("matchup_batter_vs_kind.csv")
    zbl = out("zone_batter_length.csv")
    return (out("batter_phase_profile.csv").set_index("bat"),
            mk.pivot_table(index="bat", columns="kind", values="sr_edge"),
            mk.pivot_table(index="bat", columns="kind", values="dis_edge"),
            {(r.bat, r.kind, r.length): r.ctrl_edge for r in zbl.itertuples()},
            out("zone_bowler_length_mix.csv"))


def matchup_vs_bowler(bat, bowler, kinds=None):
    """Batter's projected edge against one bowler: pace/spin strike-rate edge plus the batter's
    control edge on that bowler's stock lengths (weighted by how often he bowls them)."""
    prof, mk_sr, mk_dis, ctrl, mix = _tables()
    kind = (kinds or bowler_kind()).get(bowler)
    if kind is None:
        return 0.0, 0.0, None
    m = mix[(mix.bowl == bowler) & (mix.kind == kind)]
    pairs = [(r.share, ctrl[(bat, kind, r.length)]) for r in m.itertuples() if (bat, kind, r.length) in ctrl]
    den = sum(s for s, _ in pairs)
    c = sum(s * e for s, e in pairs) / den if den else 0.0
    return _val(mk_sr, bat, kind), c, kind


def phase_weights(over_done):
    overs = list(range(over_done + 1, 21)) or [20]
    w = {p: 0 for p in PHASE_ORDER}
    for o in overs:
        w["PP" if o <= 6 else "MID" if o <= 15 else "DEATH"] += 1
    t = sum(w.values())
    return {k: v / t for k, v in w.items()}


def recommend(candidates, over_done, bowlers, need):
    """bowlers: list of (name, overs_left). need: 1 = must attack, 0 = protect the wicket."""
    prof, mk_sr, mk_dis, _, _ = _tables()
    kinds, pw = bowler_kind(), phase_weights(over_done)
    bowlers = [(b, o) for b, o in bowlers if o > 0]
    tot = sum(o for _, o in bowlers) or 1
    rows = []
    for bat in candidates:
        pf = sum(pw[p] * _val(prof, bat, f"edge_{p}") for p in PHASE_ORDER)
        m_sr = m_c = safe = 0.0
        detail = []
        for bo, ov in bowlers:
            w = ov / tot
            sr, c, kind = matchup_vs_bowler(bat, bo, kinds)
            m_sr, m_c = m_sr + w * sr, m_c + w * c
            safe += w * (_val(mk_dis, bat, kind) if kind else 0)
            detail.append((bo, sr + 2.5 * c))
        upside = pf + m_sr + 2.5 * m_c
        best = max(detail, key=lambda d: d[1]) if detail else ("-", 0)
        worst = min(detail, key=lambda d: d[1]) if detail else ("-", 0)
        rows.append({"Batter": bat, "Score": need * upside + (1 - need) * safe * 12,
                     "Phase fit": pf, "Matchup": m_sr + 2.5 * m_c, "Safety": safe,
                     "Target": best[0], "Careful against": worst[0]})
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("Score", ascending=False).reset_index(drop=True).round(1)


def footer():
    st.divider()
    st.caption("Metric definitions: Himanish Ganjoo, *T20 Metrics: A Primer*. "
               "Data: BCCI, Cricket Australia, Cricsheet (ODC-BY), Wikidata (CC0). Built by Jagadish Alavala.")


@st.cache_resource(show_spinner="Loading ball-by-ball data…", max_entries=1)
def _parquet(path, mtime):  # one entry: the newest file replaces the old one in memory
    # cache_resource shares one copy (cache_data pickles a copy per run, ~700 MB peak, over the free-tier limit).
    # Read-only: the explorer pages filter it with masks and never change it in place. Super overs are dropped
    # here (both explorers leave them out).
    import pyarrow.parquet as pq
    d = pq.read_table(path).to_pandas(split_blocks=True, self_destruct=True)  # lower read peak than pd.read_parquet
    return d[d.innings <= 2].reset_index(drop=True)


BALLS_URL = "https://github.com/Jagadish-Alavala/t20-cricket-analytics/releases/download/data/balls.parquet"


def balls_path():
    """The per-ball file: the local build if there is one (your machine), else the copy update_data.sh publishes
    as a GitHub release file (the live app), fetched when missing or a day old. None if neither is available."""
    import shutil, time, urllib.request, uuid
    p = DATA / "balls.parquet"
    if p.exists():
        return p
    r = DATA / "balls_release.parquet"
    if not r.exists() or time.time() - r.stat().st_mtime > 86400:
        tmp = r.with_name(f"{r.name}.{uuid.uuid4().hex}.tmp")
        try:
            with urllib.request.urlopen(BALLS_URL, timeout=60) as src, open(tmp, "wb") as dst:
                shutil.copyfileobj(src, dst)
            tmp.replace(r)  # atomic: a reader never sees a half-written file
        except OSError:  # offline or no release yet: keep the old copy, or show no explorers
            tmp.unlink(missing_ok=True)
    return r if r.exists() else None


def balls():
    """Per-ball table from metrics/ball_tags.py (re-read when the file is refreshed), or None if not available."""
    p = balls_path()
    return _parquet(p, p.stat().st_mtime) if p else None


def is_local():
    """True only when running on the local machine with app/data/balls.parquet (never on hosted Cloud)."""
    return (DATA / "balls.parquet").exists()


@st.cache_data(max_entries=2)
def _match_dates_cached(db_path_str, mtime):
    import sqlite3
    con = sqlite3.connect(db_path_str)
    try:
        rows = con.execute("SELECT match_id, MIN(start_date) FROM t20_ball_metrics GROUP BY match_id").fetchall()
        return {m: str(dt)[:10] for m, dt in rows if dt}
    finally:
        con.close()


def local_match_dates():
    """Map match_id -> YYYY-MM-DD from the local SQLite database if present, else {}."""
    import os
    db = Path(os.environ.get("CRICKET_DB", str(ROOT.parent / "bcci_commentary" / "cricket.db")))
    if not db.exists():
        return {}
    return _match_dates_cached(str(db), db.stat().st_mtime)


@st.cache_data(max_entries=1)
def _match_teams_cached(mtime):
    d = balls()
    if d is None:
        return {}
    pairs = d[["match_id", "batting_team"]].dropna().drop_duplicates()
    out_map = {}
    for m, t in zip(pairs["match_id"], pairs["batting_team"]):
        out_map.setdefault(m, set()).add(t)
    return out_map


def match_teams_map():
    """Map match_id -> set of batting_team names in that match."""
    p = balls_path()
    return _match_teams_cached(p.stat().st_mtime) if p else {}


def attach_bowling_team(df):
    """Add `bowling_team` column to a sliced DataFrame using match_teams_map()."""
    tmap = match_teams_map()
    bt = df["batting_team"].astype(str)
    bow_t = []
    for m, t in zip(df["match_id"], bt):
        opts = tmap.get(m)
        if not opts:
            bow_t.append(None)
        else:
            other = [x for x in opts if x != t]
            bow_t.append(other[0] if other else None)
    return df.assign(bowling_team=bow_t)


def non_boundary_sr(runs, balls_n, fours, sixes):
    """Strike rate with fours and sixes removed (scoring rate between the ropes)."""
    nb_b = balls_n - fours - sixes
    nb_r = runs - 4 * fours - 6 * sixes
    return np.where(nb_b > 0, 100.0 * nb_r / np.where(nb_b > 0, nb_b, 1), np.nan)


def dismissal_events(d, mask):
    """Keep wickets on their real delivery. A victim may have faced zero balls."""
    events = d.loc[mask & d.team_wkt.eq(1), ["match_id","batter_key","out_key"]].copy()
    events["victim"] = events.out_key.astype("string").fillna(events.batter_key.astype("string"))
    return events


def illegal_boundary_runs(frame, group):
    """Off-bat boundary runs on no-balls. Keep the penalty in the numerator."""
    runs = frame.bat_runs.where(frame.legal.eq(0) & frame.bat_runs.isin([4, 6]), 0)
    return runs.groupby(frame[group], observed=True).sum()


def non_boundary_econ(conceded, legal_n, fours, sixes, illegal_runs=0):
    """Bowling economy with boundary deliveries (fours and sixes) removed."""
    nb_b = legal_n - fours - sixes
    nb_r = conceded - 4 * fours - 6 * sixes - illegal_runs
    return np.where(nb_b > 0, 6.0 * nb_r / np.where(nb_b > 0, nb_b, 1), np.nan)


TEAM_ALIASES = {
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Kings XI Punjab": "Punjab Kings",
    "Delhi Daredevils": "Delhi Capitals",
    "Rising Pune Supergiant": "Rising Pune Supergiants",
    "Pune Warriors": "Pune Warriors India",
}

VENUE_ALIASES = {
    "M Chinnaswamy Stadium, Bangalore": "M.Chinnaswamy Stadium, Bengaluru",
    "MA Chidambaram Stadium": "MA Chidambaram Stadium, Chepauk, Chennai",
    "Rajiv Gandhi International Stadium, Uppal": "Rajiv Gandhi International Stadium, Hyderabad",
    "Feroz Shah Kotla, Delhi": "Arun Jaitley Stadium, New Delhi",
    "Sardar Patel Stadium, Motera, Ahmedabad": "Narendra Modi Stadium, Ahmedabad",
    "IS Bindra Stadium, Mohali": "Punjab Cricket Association IS Bindra Stadium, Mohali",
    "Inderjit Singh Bindra Stadium, Mohali": "Punjab Cricket Association IS Bindra Stadium, Mohali",
    "Punjab Cricket Association Stadium, Mohali": "Punjab Cricket Association IS Bindra Stadium, Mohali",
    "Punjab Cricket Association Stadium, Mohali, Chandigarh": "Punjab Cricket Association IS Bindra Stadium, Mohali",
}


def norm_team_series(s):
    """Normalize franchise rebrands (RCB, PBKS, DC, RPS, PWI) while keeping nulls intact."""
    out_s = s.astype(object)
    return out_s.where(out_s.isna(), out_s.astype(str).replace(TEAM_ALIASES))


def norm_venue_series(s):
    """Normalize split stadium spellings across Cricsheet/BCCI/CA feeds while keeping nulls intact."""
    out_s = s.astype(object)
    return out_s.where(out_s.isna(), out_s.astype(str).replace(VENUE_ALIASES))


@st.cache_data(max_entries=2)
def _entry_wkts_cached(db_path_str, mtime):
    import sqlite3
    con = sqlite3.connect(db_path_str)
    try:
        rows = con.execute(
            "SELECT match_id, innings, batter_key, MIN(wkts_before) FROM t20_ball_metrics GROUP BY match_id, innings, batter_key"
        ).fetchall()
        return {(m, int(i), bk): int(w) for m, i, bk, w in rows if w is not None}
    finally:
        con.close()


def local_entry_wkts():
    """Map (match_id, innings, batter_key) -> wickets down when the batter arrived, from local DB if present."""
    import os
    db = Path(os.environ.get("CRICKET_DB", str(ROOT.parent / "bcci_commentary" / "cricket.db")))
    if not db.exists():
        return {}
    return _entry_wkts_cached(str(db), db.stat().st_mtime)


@st.cache_data(max_entries=2)
def _par_table_cached(db_path_str, mtime):
    import sqlite3
    con = sqlite3.connect(db_path_str)
    try:
        df = pd.read_sql("SELECT match_id, league, year, venue, ground, start_date, first_total, won_batting_first, par, clean, balls1, balls2, lam FROM t20_par", con)
        return df
    finally:
        con.close()


def local_par_table():
    """Load t20_par table from local SQLite DB if present, else empty DataFrame."""
    import os
    db = Path(os.environ.get("CRICKET_DB", str(ROOT.parent / "bcci_commentary" / "cricket.db")))
    if not db.exists():
        return pd.DataFrame()
    return _par_table_cached(str(db), db.stat().st_mtime)


def build_dynamic_field_html(bat_name, df_bat, hand_str):
    """Build an interactive bowler's-end SVG field plan from filtered balls.parquet rows for any batter."""
    import json
    from html import escape
    zone_map = {
        "Fine leg": "1", "Square leg": "2", "Mid wicket": "3", "Long on": "4",
        "Long off": "5", "Cover": "6", "Point": "7", "Third man": "8",
    }
    z_df = df_bat.dropna(subset=["zone"]).copy()
    z_df["zid"] = z_df["zone"].astype(str).map(zone_map)
    z_df = z_df[z_df["zid"].notna()]
    tot_runs = max(float(z_df["bat_runs"].sum()), 1.0)
    wagon = {}
    outs = {}
    for zid in [str(i) for i in range(1, 9)]:
        sub_z = z_df[z_df["zid"] == zid]
        wagon[zid] = round(100.0 * float(sub_z["bat_runs"].sum()) / tot_runs, 1)
        n_c = int(((sub_z["out"] == 1) & (sub_z["dismissal"] == "Caught")).sum())
        if n_c > 0:
            outs[zid] = n_c

    def _plan_str(k_name):
        sub_k = df_bat[df_bat["kind"] == k_name]
        if len(sub_k) < 15:
            return "insufficient sample"
        if "match_id" not in sub_k:
            return "insufficient sample"
        cells = sub_k.groupby(["length","line"], observed=True).agg(
            balls=("raa","size"), games=("match_id","nunique"), rate=("raa","mean"))
        cells = cells[(cells.balls>=15) & (cells.games>=3)]
        if cells.empty:
            return "insufficient joint sample"
        length, line = cells.rate.idxmin()
        row = cells.loc[(length,line)]
        return f"{length} · {line} ({row.balls:.0f} balls, {row.games:.0f} matches, {100*row.rate:+.0f} RAA/100)"

    phases = set(df_bat["phase"].dropna()) if "phase" in df_bat else set()
    pace_li = df_bat[(df_bat["kind"] == "pace") & df_bat["line"].notna()].groupby("line", observed=True).agg(b=("raa", "size"), r=("raa", "mean"))
    pace_li = pace_li[pace_li.b >= 10]
    weak_line = pace_li.r.idxmin() if len(pace_li) else "Outside off"
    weak_dir = {
        "Outside off": "OUTSIDE_OFFSTUMP", "Wide off": "WIDE_OUTSIDE_OFFSTUMP",
        "Stumps": "ON_THE_STUMPS", "Leg": "DOWN_LEG", "Wide leg": "DOWN_LEG",
    }.get(str(weak_line), "OUTSIDE_OFFSTUMP")

    payload = {
        "hand": "LHB" if hand_str == "Left" else "RHB",
        "wagon": wagon,
        "outside": (2 if "PP" in phases else 5) if len(phases)==1 else 0,
        "outs": outs,
        "plan_pace": _plan_str("pace"),
        "plan_spin": _plan_str("spin"),
        "weak_dir_pace": weak_dir,
    }
    p_json = json.dumps(payload)
    title_txt = escape(f"{bat_name} · {len(df_bat):,} balls")
    return f"""<div style="font-family:system-ui,Arial;max-width:560px;margin:auto;background:#0d1a2b;color:#e5e7eb;padding:14px;border-radius:12px">
<div style="display:flex;gap:10px;align-items:center;margin-bottom:6px">
<span style="font-weight:700;font-size:15px">{title_txt}</span>
<span style="color:#94a3b8;font-size:13px">{payload['hand']}</span>
<label style="margin-left:auto;font-size:13px;color:#cbd5e1;cursor:pointer"><input type="checkbox" id="showOuts" checked> show illustrative catch sectors</label></div>
<svg id="fld" viewBox="0 0 520 560" style="width:100%"></svg>
<div style="display:flex;gap:16px;font-size:12px;margin:2px 0 4px 6px">
<span><span style="color:#ffd23f">&#9679;</span> boundary rider</span>
<span><span style="color:#4ade80">&#9679;</span> saver / deep</span>
<span><span style="color:#f87171">&#9679;</span> catcher (weak zone)</span></div>
<div id="plan" style="margin-top:4px;font-size:13.5px;line-height:1.5"></div>
<div style="margin-top:5px;color:#7c8aa0;font-size:11px">Illustrative placements for a single phase. Mixed phases show scoring sectors only. Seen from bowler's end: WK at top, B = bowler at bottom.</div></div>
<script>
const p={p_json};
const ZA={{1:-157.5,2:-112.5,3:-67.5,4:-22.5,5:22.5,6:67.5,7:112.5,8:157.5}};
const ZN={{1:"fine leg",2:"square leg",3:"mid-wkt",4:"long-on",5:"long-off",6:"cover",7:"point",8:"third man"}};
const CX=260, CY=270, R=190;
function P2(a,f){{a=(a+180)*Math.PI/180;return [CX+Math.sin(a)*f*R, CY-Math.cos(a)*f*R];}}
function draw(){{
 const mir=(p.hand==="LHB")?-1:1, w=p.wagon, mx=Math.max(...Object.values(w), 1);
 let s=`<circle cx=${{CX}} cy=${{CY}} r=${{R}} fill="#0f1620" stroke="#fff" stroke-width=3 />`;
 for(let z=1;z<=8;z++){{const a=ZA[z]*mir,[x0,y0]=P2(a-22.5,1),[x1,y1]=P2(a+22.5,1);
   s+=`<path d="M${{CX}} ${{CY}} L${{x0.toFixed(1)}} ${{y0.toFixed(1)}} A${{R}} ${{R}} 0 0 1 ${{x1.toFixed(1)}} ${{y1.toFixed(1)}} Z" fill="#f2b807" opacity=${{(0.05+w[z]/mx*0.5).toFixed(2)}} />`;}}
 for(let k=0;k<8;k++){{const t=k*45*Math.PI/180;s+=`<line x1=${{CX}} y1=${{CY}} x2=${{(CX+Math.sin(t)*R).toFixed(1)}} y2=${{(CY-Math.cos(t)*R).toFixed(1)}} stroke="#fff" stroke-width=1 opacity=.35 />`;}}
 s+=`<circle cx=${{CX}} cy=${{CY}} r=${{R*0.55}} fill="none" stroke="#fff" stroke-width=1 stroke-dasharray="4 4" opacity=.32 />`;
 for(let z=1;z<=8;z++){{const[x,y]=P2(ZA[z]*mir,1.17);
   s+=`<text x=${{x.toFixed(0)}} y=${{(y-3).toFixed(0)}} font-size=11 fill="#fff" text-anchor="middle">${{ZN[z]}}</text>`;
   s+=`<text x=${{x.toFixed(0)}} y=${{(y+11).toFixed(0)}} font-size=11 font-weight=700 fill="#ffd23f" text-anchor="middle">${{w[z]}}%</text>`;}}
 s+=`<rect x=${{CX-10}} y=${{CY-36}} width=20 height=72 rx=2 fill="#c9a86a" opacity=.9 />`;
 [[180,"WK"],[0,"B"]].forEach(([a,t])=>{{const[x,y]=P2(a,0.40);
   s+=`<circle cx=${{x.toFixed(0)}} cy=${{y.toFixed(0)}} r=9 fill="#e2e8f0"/><text x=${{x.toFixed(0)}} y=${{(y+3.5).toFixed(0)}} font-size=8.5 font-weight=700 fill="#0d1a2b" text-anchor="middle">${{t}}</text>`;}});
 const zs=Object.keys(w).map(Number).sort((a,b)=>w[b]-w[a]), F=[];
 if(p.outside)zs.forEach((z,i)=>F.push({{a:ZA[z]*mir,f:i<p.outside?0.85:0.46,c:i<p.outside?"#ffd23f":"#4ade80"}}));
 const wl={{"OUTSIDE_OFFSTUMP":[155,0.44],"WIDE_OUTSIDE_OFFSTUMP":[125,0.42],"ON_THE_STUMPS":[-25,0.30],"DOWN_LEG":[-155,0.44]}}[p.weak_dir_pace];
 if(wl && p.outside)F.push({{a:wl[0]*mir,f:wl[1],c:"#f87171"}});
 if(document.getElementById("showOuts").checked && p.outs){{
   for(let z=1;z<=8;z++){{const n=p.outs[z]||0;
     for(let i=0;i<n;i++){{const aj=ZA[z]*mir + (((i*67+z*31)%35)-17); const rf=0.44+(((i*53+z*19)%50)/100);
       const[x,y]=P2(aj,rf); s+=`<circle cx=${{x.toFixed(1)}} cy=${{y.toFixed(1)}} r=3.2 fill="#ff6b6b" stroke="#fff" stroke-width=0.4 opacity=0.85 />`;}}}}}}
 F.forEach(f=>{{const[x,y]=P2(f.a,f.f);s+=`<circle cx=${{x.toFixed(0)}} cy=${{y.toFixed(0)}} r=9 fill=${{f.c}} stroke="#0d1a2b" stroke-width=1.5 />`;}});
 document.getElementById("fld").innerHTML=s;
 document.getElementById("plan").innerHTML=`<b style="color:#f2b807">Lowest observed joint RAA</b> &nbsp; vs pace: <span style="color:#fca5a5">${{p.plan_pace}}</span><br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; vs spin: <span style="color:#fca5a5">${{p.plan_spin}}</span>`;
}}
document.getElementById("showOuts").onchange=draw; draw();
</script>"""


def tiles(items, min_w=120, cols=None):
    """Stat strip: items are (label, value, sub, colour, tooltip). `cols` fixes the count per row on wide
    screens (it falls back to wrapping on narrow ones); colour is only for signed deltas and status."""
    from html import escape
    cells = "".join(
        f"<div class='tile' title='{escape(tip or '')}'><div class='l'>{escape(label)}{' ⓘ' if tip else ''}</div>"
        f"<div class='v' style='color:{colour or INK}'>{escape(value)}</div><div class='s'>{escape(sub or '')}</div></div>"
        for label, value, sub, colour, tip in items)
    n = cols or len(items)
    st.markdown(f"<style>.t{n}{{grid-template-columns:repeat({n},minmax(0,1fr))}}"
                f"@media (max-width:1100px){{.t{n}{{grid-template-columns:repeat(auto-fill,minmax({min_w}px,1fr))}}}}</style>"
                f"<div class='tiles t{n}'>{cells}</div>", unsafe_allow_html=True)


def signed(v):
    """Text colour for a signed value: green up, red down (the sign is always shown too)."""
    return GOOD if v > 0 else BAD if v < 0 else None


# ---------------------------------------------------------------- explorer helpers (batter and bowler pages)
LENGTHS = ["Full toss", "Yorker", "Full", "Good", "Back of length", "Short"]
LINES = ["Wide off", "Outside off", "Stumps", "Leg", "Wide leg"]
SECTORS = ["Third man", "Point", "Cover", "Long off", "Long on", "Mid wicket", "Square leg", "Fine leg"]
OFF_SIDE = SECTORS[:4]
VARIATIONS = ["Stock", "Swing/seam in", "Swing/seam away", "Reverse swing", "Slower ball", "Cutter", "Quicker ball",
              "Googly", "Arm ball", "Top spinner", "Slider/flipper", "Carrom ball", "Doosra"]
EXPLORER_PHASES = {"PP": "Powerplay (1-6)", "Mid1": "Middle 1 (7-11)", "Mid2": "Middle 2 (12-16)", "Slog": "Slog (17-20)"}


def ordinal(n):
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def rank_tiles(field, who, cols, label):
    """Rank `who` in `field` (one row per player, higher is better) on each (name, column) pair."""
    import numpy as np  # noqa: F401
    items = []
    for k, col in cols:
        rk = int(field[col].rank(ascending=False, method="min")[who])
        pct = round(100 * (1 - (rk - 1) / len(field)))
        items.append((f"{k} per ball", f"#{rk}", f"of {len(field):,} · {ordinal(pct)} percentile",
                      GOOD if pct >= 75 else WARN if pct >= 40 else BAD, None))
    st.markdown(f"<div class='app-eyebrow'>Rankings · among the {len(field):,} {label} under the same filters</div>",
                unsafe_allow_html=True)
    tiles(items, min_w=170)


# Pitch-map geometry, in metres. No ball-tracking in public commentary, so each line/length band is drawn at its
# usual place on the pitch (lengths for pace: yorker 0-2 m from the stumps ... short 10 m+). Full tosses don't pitch.
LEN_M = {"Yorker": (0, 2), "Full": (2, 6), "Good": (6, 8), "Back of length": (8, 10), "Short": (10, 14)}
LINE_M = {"Wide off": (-1.0, -0.55), "Outside off": (-0.55, -0.15), "Stumps": (-0.15, 0.15), "Leg": (0.15, 0.55),
          "Wide leg": (0.55, 1.0), "All lines": (-1.0, 1.0)}  # "All lines": length-only view when line isn't recorded


def pitch_map(cells, metric, fmt, mid, good_high=True, sequential=False, left_handed=False, height=620):
    """Line x length pitch map seen from the bowler's end, stumps at the top. cells: one row per (length, line) with
    `balls` and the metric. Diverging: red = good for the batter, blue = good for the bowler, grey = average.
    A right-hander's off side is on the left from the bowler's end; mirrored for a left-hander."""
    import altair as alt
    flip = -1 if left_handed else 1
    c = cells.assign(length=cells.length.astype(str), line=cells.line.astype(str))
    c = c[c.length.isin(list(LEN_M)) & c.line.isin(list(LINE_M))].copy()
    if c.empty:
        st.caption("No pitch-map cells meet the current filters and minimum sample.")
        return
    c["y"], c["y2"] = c.length.map(lambda l: LEN_M[l][0]), c.length.map(lambda l: LEN_M[l][1])
    xa, xb = c.line.map(lambda l: LINE_M[l][0] * flip), c.line.map(lambda l: LINE_M[l][1] * flip)
    c["x"], c["x2"] = np.minimum(xa, xb), np.maximum(xa, xb)
    c["cx"], c["cy"] = (c.x + c.x2) / 2, (c.y + c.y2) / 2
    c["n"] = c.balls.astype(int).astype(str) + "b"
    X = alt.X("x:Q", scale=alt.Scale(domain=[-2.75, 1.65]), axis=None)
    Y = alt.Y("y:Q", scale=alt.Scale(domain=[-1.6, 14.4], reverse=True), axis=None)
    ends = ["#2563eb", "#dc2626"] if good_high else ["#dc2626", "#2563eb"]
    scale = (alt.Scale(range=SEQ) if sequential else
             alt.Scale(range=[ends[0], DIV_MID, ends[1]], domainMid=mid, interpolate="lab"))
    pitch = alt.Chart(pd.DataFrame({"x": [-1.52], "x2": [1.52], "y": [-1.2], "y2": [14.4]})).mark_rect(
        color="#f1f5f9", stroke=GRID, cornerRadius=4).encode(x=X, x2="x2:Q", y=Y, y2="y2:Q")
    crease = alt.Chart(pd.DataFrame({"x": [-1.52], "x2": [1.52], "y": [0]})).mark_rule(color=INK2, strokeWidth=1.5).encode(
        x="x:Q", x2="x2:Q", y="y:Q")
    stumps = alt.Chart(pd.DataFrame({"x": [-0.135, -0.02, 0.095], "x2": [-0.095, 0.02, 0.135], "y": [-0.8] * 3, "y2": [-0.05] * 3})
                       ).mark_rect(color=INK).encode(x="x:Q", x2="x2:Q", y="y:Q", y2="y2:Q")
    tips = ["length", "line", "balls"] + [alt.Tooltip(f"{k}:Q", format=".2f") for k in c.columns[:len(cells.columns)]
                                         if k not in ("length", "line", "balls") and pd.api.types.is_numeric_dtype(c[k])]
    rect = alt.Chart(c).mark_rect(stroke="#ffffff", strokeWidth=2, cornerRadius=3).encode(
        x="x:Q", x2="x2:Q", y="y:Q", y2="y2:Q", color=alt.Color(f"{metric}:Q", scale=scale, legend=alt.Legend(
            orient="bottom", title=metric, gradientLength=220)), tooltip=tips)
    val = alt.Chart(c).mark_text(fontSize=13, fontWeight="bold", color="#0f172a", dy=-6).encode(
        x="cx:Q", y="cy:Q", text=alt.Text(f"{metric}:Q", format=fmt))
    cnt = alt.Chart(c).mark_text(fontSize=9, color="#334155", opacity=.9, dy=9).encode(x="cx:Q", y="cy:Q", text="n:N")
    lens = pd.DataFrame({"t": [f"{k} · {a}-{b} m" if k != "Short" else "Short · 10 m+" for k, (a, b) in LEN_M.items()],
                         "x": [-1.62] * 5, "y": [(a + b) / 2 for a, b in LEN_M.values()]})
    len_lab = alt.Chart(lens).mark_text(align="right", fontSize=11, color=INK2).encode(x="x:Q", y="y:Q", text="t:N")
    shown = [l for l in LINE_M if l != "All lines"] if (c.line != "All lines").any() else ["All lines"]
    lines = pd.DataFrame({"t": shown, "x": [flip * sum(LINE_M[l]) / 2 for l in shown],
                          "y": [-1.45, -0.95, -1.45, -0.95, -1.45][:len(shown)]})  # staggered so neighbours don't collide
    line_lab = alt.Chart(lines).mark_text(fontSize=10, color=MUTED, angle=0).encode(x="x:Q", y="y:Q", text="t:N")
    chart = alt.layer(pitch, crease, stumps, rect, val, cnt, len_lab, line_lab).resolve_scale(color="independent")
    st.altair_chart(chart.properties(height=height), width="stretch")


def _field(R=205, inner=True):
    """Boundary (and 30-yard) circle plus the pitch, as Altair layers on a square -R..R canvas."""
    import altair as alt
    import numpy as np
    t = np.linspace(0, 2 * np.pi, 181)
    rings = [pd.DataFrame({"x": R * np.cos(t), "y": R * np.sin(t), "o": range(181), "ring": "boundary"})]
    if inner:
        rings.append(pd.DataFrame({"x": .55 * R * np.cos(t), "y": .55 * R * np.sin(t), "o": range(181), "ring": "inner"}))
    ring = alt.Chart(pd.concat(rings)).mark_line(strokeWidth=1.2).encode(
        x=alt.X("x:Q", scale=alt.Scale(domain=[-R - 8, R + 8]), axis=None),
        y=alt.Y("y:Q", scale=alt.Scale(domain=[-R - 8, R + 8]), axis=None), order="o:Q", detail="ring:N",
        color=alt.Color("ring:N", scale=alt.Scale(domain=["boundary", "inner"], range=[INK2, GRID]), legend=None))
    pitch = alt.Chart(pd.DataFrame({"x": [-4], "x2": [4], "y": [-22], "y2": [22]})).mark_rect(color="#cbd5e1").encode(
        x="x:Q", x2="x2:Q", y="y:Q", y2="y2:Q")
    return ring + pitch


def _xy(df):
    """CA shot angle/distance -> plot x, y seen from the bowler's end: keeper at the top, bowler at the bottom.
    CA measures counter-clockwise with the keeper at 90 degrees, so it plots as is, and a right-hander's
    off side falls on the left (matches the pitch map and the field plan)."""
    import numpy as np
    a = np.deg2rad(df.ang.astype(float))
    m = df.mag.clip(upper=200).astype(float)
    x = np.cos(a) * m
    # ponytail: the feed mirrors `ang` for some leagues and hands but not others; the zone label is reliable
    # (shot types land where they should), so a shot plotted on the wrong side of its zone is mirrored back.
    want = np.where(df.zone.isin(OFF_SIDE), -1, 1) * np.where(df.bat_hand == "Left", -1, 1)
    x = np.where(df.zone.notna() & (np.sign(x) == -want), -x, x)
    return df.assign(x=x, y=np.sin(a) * m, x0=0.0, y0=0.0)


def wagon(z, title=None, size=360):
    """Every scoring shot as a line from the batter: fours blue, sixes orange, the rest grey."""
    import altair as alt
    d = _xy(z[(z.bat_runs > 0) & z.ang.notna()])
    d = d.assign(kind=d.bat_runs.map(lambda r: "Six" if r == 6 else "Four" if r == 4 else "1-3 runs"))
    lines = alt.Chart(d.sort_values("bat_runs")).mark_rule(strokeWidth=1.1, opacity=.6).encode(
        x="x0:Q", y="y0:Q", x2="x:Q", y2="y:Q",
        color=alt.Color("kind:N", title=None, scale=alt.Scale(domain=["1-3 runs", "Four", "Six"], range=["#55544f", BLUE, ORANGE]), legend=None))
    chart = alt.layer(_field(), lines).resolve_scale(color="independent")
    st.altair_chart(chart.properties(width=size, height=size, title=title or ""), width="content")
    st.markdown(f"<span style='color:{BLUE}'>━ four</span> &nbsp; <span style='color:{ORANGE}'>━ six</span> &nbsp; "
                f"<span style='color:#8a8984'>━ 1–3 runs</span>", unsafe_allow_html=True)  # legend kept outside the plot
    return len(d)


def catch_map(z, title=None, size=360):
    """Where catches were taken (caught dismissals with a recorded shot end point)."""
    import altair as alt
    d = _xy(z[(z.dismissal == "Caught") & z.ang.notna()])
    dots = alt.Chart(d).mark_circle(size=70, color="#dc2626", opacity=.9, stroke="#ffffff", strokeWidth=1).encode(
        x="x:Q", y="y:Q", tooltip=[alt.Tooltip("mag:Q", title="distance", format=".0f")])
    st.altair_chart(alt.layer(_field(), dots).resolve_scale(color="independent")
                    .properties(width=size, height=size, title=title or ""), width="content")
    return len(d)


def wheel(z, left_handed, title=None, size=480):
    """Shot zones: a radial bar per 45-degree sector, length = share of runs, labelled with share, strike rate and
    balls. Seen from the bowler's end: keeper at the top, a right-hander's off side on the left."""
    import altair as alt
    import numpy as np
    g = z.groupby("zone", observed=True).agg(balls=("bat_runs", "size"), runs=("bat_runs", "sum"),
                                             outs=("out", "sum")).reindex(SECTORS).fillna(0).reset_index()
    g["share"] = 100 * g.runs / max(g.runs.sum(), 1)
    g["sr"] = 100 * g.runs / g.balls.replace(0, np.nan)
    order = SECTORS if left_handed else SECTORS[::-1]
    g["theta0"] = g.zone.map({s: i for i, s in enumerate(order)}) * 45 * np.pi / 180  # fine leg/third man at the top
    g["theta1"], g["mid"] = g.theta0 + np.pi / 4, g.theta0 + np.pi / 8
    g["r"] = 18 + 117 * np.sqrt(g.share.clip(lower=0) / max(g.share.max(), 1))  # area, not radius, tracks the share
    g["label"] = g.share.round(1).astype(str) + "%"
    g["label2"] = g.sr.round(0).fillna(0).astype(int).astype(str) + " SR · " + g.balls.astype(int).astype(str) + "b"
    base = alt.Chart(g)
    ring = alt.Chart(pd.DataFrame({"t0": [0], "t1": [2 * np.pi]})).mark_arc(
        outerRadius=140, innerRadius=139, color=GRID).encode(theta=alt.Theta("t0:Q", scale=None), theta2="t1:Q")
    arcs = base.mark_arc(innerRadius=0, stroke="#ffffff", strokeWidth=2, opacity=.92).encode(
        theta=alt.Theta("theta0:Q", scale=None), theta2="theta1:Q", radius=alt.Radius("r:Q", scale=None),
        color=alt.value("#2563eb"),
        tooltip=["zone", "runs", alt.Tooltip("share:Q", format=".1f", title="% of runs"),
                 alt.Tooltip("sr:Q", format=".0f", title="strike rate"), "balls", "outs"])
    t1 = base.mark_text(radius=168, fontSize=13, fontWeight="bold", color=INK, dy=-7).encode(
        theta=alt.Theta("mid:Q", scale=None), text="label:N")
    t2 = base.mark_text(radius=168, fontSize=10, color=INK2, dy=8).encode(theta=alt.Theta("mid:Q", scale=None), text="label2:N")
    names = base.mark_text(radius=210, fontSize=10, color=MUTED, fontStyle="italic").encode(theta=alt.Theta("mid:Q", scale=None), text="zone:N")
    st.altair_chart((ring + arcs + t1 + t2 + names).properties(width=size, height=size, title=title or ""),
                    width="content")
    return g


OUTCOMES = ["Out", "Dot", "1-3", "Four", "Six"]


def outcome_bars(x, by, order):
    """Share of balls ending in each outcome, per group (100% bars)."""
    import altair as alt
    o = np.where(x.out == 1, "Out", np.where(x.bat_runs == 0, "Dot", np.where(x.bat_runs == 4, "Four",
                 np.where(x.bat_runs == 6, "Six", "1-3"))))
    t = x.assign(outcome=o).groupby([by, "outcome"], observed=True).size().rename("n").reset_index()
    t["pct"] = 100 * t.n / t.groupby(by, observed=True).n.transform("sum")
    t["rank"] = t.outcome.map({k: i for i, k in enumerate(OUTCOMES)})
    st.altair_chart(alt.Chart(t).mark_bar(stroke="#ffffff", strokeWidth=2).encode(
        y=alt.Y(f"{by}:N", sort=order, title=None), x=alt.X("pct:Q", title="% of balls", stack="normalize",
                                                            axis=alt.Axis(format="%")),
        color=alt.Color("outcome:N", title=None, scale=alt.Scale(domain=OUTCOMES, range=["#dc2626", "#94a3b8", "#60a5fa", BLUE, ORANGE]),
                        legend=alt.Legend(orient="top")),
        order="rank:Q", tooltip=[by, "outcome", alt.Tooltip("pct:Q", format=".1f"), "n"]).properties(height=34 * len(order) + 40),
        width="stretch")


def build_printable_brief_html(title, subtitle, kpis, sections, footnote=None):
    """Build a standalone, print-ready 1-page HTML brief for GMs and coaches (zero external assets)."""
    from html import escape

    kpi_html = "".join(
        f"<div class='kpi'><div class='k-l'>{escape(str(lbl))}</div>"
        f"<div class='k-v'>{escape(str(val))}</div>"
        f"<div class='k-s'>{escape(str(sub))}</div></div>"
        for lbl, val, sub in kpis
    )

    sec_parts = []
    for heading, note, df in sections:
        tbl = df.to_html(index=False, border=0, classes="tbl", na_rep="—")
        note_html = f"<p class='note'>{escape(str(note))}</p>" if note else ""
        sec_parts.append(f"<section><h2>{escape(str(heading))}</h2>{note_html}{tbl}</section>")

    foot = escape(str(footnote)) if footnote else "Jagadish Alavala · T20 Franchise Analytics War Room"
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{escape(str(title))}</title>
<style>
  @page {{ margin: 14mm; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #111827; margin: 0; padding: 24px 28px; background: #ffffff; line-height: 1.4; }}
  .eyebrow {{ font-size: 11px; letter-spacing: .09em; text-transform: uppercase; color: #6b7280; margin-bottom: 4px; }}
  h1 {{ font-size: 22px; margin: 0 0 4px 0; color: #0f172a; }}
  .sub {{ font-size: 13px; color: #475569; margin: 0 0 16px 0; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin-bottom: 18px; }}
  .kpi {{ border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px 12px; background: #f8fafc; }}
  .k-l {{ font-size: 10px; text-transform: uppercase; letter-spacing: .06em; color: #64748b; }}
  .k-v {{ font-size: 18px; font-weight: 700; color: #0f172a; margin: 2px 0; }}
  .k-s {{ font-size: 11px; color: #475569; }}
  section {{ margin-bottom: 18px; break-inside: avoid; }}
  h2 {{ font-size: 14px; text-transform: uppercase; letter-spacing: .05em; color: #1e293b; border-bottom: 2px solid #0f172a; padding-bottom: 4px; margin: 0 0 6px 0; }}
  .note {{ font-size: 12px; color: #475569; margin: 0 0 8px 0; }}
  table.tbl {{ width: 100%; border-collapse: collapse; font-size: 11.5px; }}
  table.tbl th {{ text-align: left; background: #f1f5f9; color: #0f172a; padding: 6px 8px; border-bottom: 1.5px solid #cbd5e1; font-weight: 600; }}
  table.tbl td {{ padding: 5px 8px; border-bottom: 1px solid #e2e8f0; }}
  table.tbl tr:nth-child(even) td {{ background: #fafafa; }}
  footer {{ margin-top: 20px; padding-top: 8px; border-top: 1px solid #e2e8f0; font-size: 10.5px; color: #64748b; }}
</style></head><body>
  <div class="eyebrow">T20 Franchise Analytics War Room · Printable Brief</div>
  <h1>{escape(str(title))}</h1>
  <p class="sub">{escape(str(subtitle))}</p>
  <div class="kpis">{kpi_html}</div>
  {"".join(sec_parts)}
  <footer>{foot}</footer>
</body></html>"""
