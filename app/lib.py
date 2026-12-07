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

# ---------------------------------------------------------------- one visual system (see .streamlit/config.toml)
BLUE, ORANGE = "#3987e5", "#d95926"          # categorical slots 1-2: pace / spin, or series 1 / series 2
INK, INK2, MUTED = "#f0efec", "#c3c2b7", "#898781"
SURFACE, LINE_C, GRID = "#1a1a19", "#2c2c2a", "#383835"
GOOD, WARN, BAD = "#0ca30c", "#fab219", "#d03b3b"   # status only (with a label), never a series colour
PACE_SPIN = {"domain": ["pace", "spin"], "range": [BLUE, ORANGE]}
SEQ = ["#0d366b", "#86b6ef"]                  # one-hue blue ramp for magnitudes
DIV_MID = "#383835"                           # neutral grey midpoint for diverging scales

CSS = f"""
<style>
.block-container {{padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1280px;}}
h1 {{font-size: 2.1rem !important; letter-spacing: -0.01em;}}
.app-sub {{color: {INK2}; font-size: 1.02rem; margin: -0.6rem 0 1.2rem 0; max-width: 62rem;}}
.app-eyebrow {{color: {MUTED}; font-size: .74rem; letter-spacing: .09em; text-transform: uppercase; margin-bottom: .2rem;}}
.tiles {{display: grid; gap: 8px; margin: 4px 0 14px;}}
.tile {{background: {SURFACE}; border: 1px solid rgba(255,255,255,.08); border-radius: 10px; padding: 10px 13px;}}
.tile .l {{color: {MUTED}; font-size: .7rem; letter-spacing: .07em; text-transform: uppercase; line-height: 1.35;
          min-height: 1.9em;}}
.tile .v {{color: {INK}; font-size: 1.5rem; font-weight: 700; line-height: 1.3; white-space: nowrap;}}
.tile .s {{color: {INK2}; font-size: .78rem; opacity: .85;}}
.stTabs [data-baseweb="tab-list"] {{gap: 1.4rem;}}
.stTabs [data-baseweb="tab"] {{font-weight: 600;}}
[data-testid="stCaptionContainer"] {{color: {MUTED};}}
</style>
"""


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
    c["y"], c["y2"] = c.length.map(lambda l: LEN_M[l][0]), c.length.map(lambda l: LEN_M[l][1])
    xa, xb = c.line.map(lambda l: LINE_M[l][0] * flip), c.line.map(lambda l: LINE_M[l][1] * flip)
    c["x"], c["x2"] = np.minimum(xa, xb), np.maximum(xa, xb)
    c["cx"], c["cy"] = (c.x + c.x2) / 2, (c.y + c.y2) / 2
    c["n"] = c.balls.astype(int).astype(str) + "b"
    X = alt.X("x:Q", scale=alt.Scale(domain=[-2.75, 1.65]), axis=None)
    Y = alt.Y("y:Q", scale=alt.Scale(domain=[-1.6, 14.4], reverse=True), axis=None)
    ends = ["#3987e5", "#e66767"] if good_high else ["#e66767", "#3987e5"]
    scale = (alt.Scale(range=SEQ) if sequential else
             alt.Scale(range=[ends[0], DIV_MID, ends[1]], domainMid=mid, interpolate="lab"))
    pitch = alt.Chart(pd.DataFrame({"x": [-1.52], "x2": [1.52], "y": [-1.2], "y2": [14.4]})).mark_rect(
        color="#1d1c1a", stroke=GRID, cornerRadius=4).encode(x=X, x2="x2:Q", y=Y, y2="y2:Q")
    crease = alt.Chart(pd.DataFrame({"x": [-1.52], "x2": [1.52], "y": [0]})).mark_rule(color=INK2, strokeWidth=1.5).encode(
        x="x:Q", x2="x2:Q", y="y:Q")
    stumps = alt.Chart(pd.DataFrame({"x": [-0.135, -0.02, 0.095], "x2": [-0.095, 0.02, 0.135], "y": [-0.8] * 3, "y2": [-0.05] * 3})
                       ).mark_rect(color=INK).encode(x="x:Q", x2="x2:Q", y="y:Q", y2="y2:Q")
    tips = ["length", "line", "balls"] + [alt.Tooltip(f"{k}:Q", format=".2f") for k in c.columns[:len(cells.columns)]
                                         if k not in ("length", "line", "balls") and pd.api.types.is_numeric_dtype(c[k])]
    rect = alt.Chart(c).mark_rect(stroke="#121211", strokeWidth=2, cornerRadius=3).encode(
        x="x:Q", x2="x2:Q", y="y:Q", y2="y2:Q", color=alt.Color(f"{metric}:Q", scale=scale, legend=alt.Legend(
            orient="bottom", title=metric, gradientLength=220)), tooltip=tips)
    val = alt.Chart(c).mark_text(fontSize=13, fontWeight="bold", color="#ffffff", dy=-6).encode(
        x="cx:Q", y="cy:Q", text=alt.Text(f"{metric}:Q", format=fmt))
    cnt = alt.Chart(c).mark_text(fontSize=9, color="#e6e4dd", opacity=.8, dy=9).encode(x="cx:Q", y="cy:Q", text="n:N")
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
    pitch = alt.Chart(pd.DataFrame({"x": [-4], "x2": [4], "y": [-22], "y2": [22]})).mark_rect(color="#3a3a37").encode(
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
    dots = alt.Chart(d).mark_circle(size=70, color="#e66767", opacity=.9, stroke="#121211", strokeWidth=1).encode(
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
    arcs = base.mark_arc(innerRadius=0, stroke="#121211", strokeWidth=2, opacity=.95).encode(
        theta=alt.Theta("theta0:Q", scale=None), theta2="theta1:Q", radius=alt.Radius("r:Q", scale=None),
        color=alt.value("#2a5c96"),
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
    st.altair_chart(alt.Chart(t).mark_bar(stroke="#121211", strokeWidth=2).encode(
        y=alt.Y(f"{by}:N", sort=order, title=None), x=alt.X("pct:Q", title="% of balls", stack="normalize",
                                                            axis=alt.Axis(format="%")),
        color=alt.Color("outcome:N", title=None, scale=alt.Scale(domain=OUTCOMES, range=["#e66767", "#4a4a47", "#86b6ef", BLUE, ORANGE]),
                        legend=alt.Legend(orient="top")),
        order="rank:Q", tooltip=[by, "outcome", alt.Tooltip("pct:Q", format=".1f"), "n"]).properties(height=34 * len(order) + 40),
        width="stretch")
