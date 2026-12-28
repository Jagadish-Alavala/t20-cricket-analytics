"""Cheat sheets for batters, bowlers and grounds. Draws app/data/cheat_sheets.json, built by metrics/cheat_sheets.py."""
import json
from datetime import date
from html import escape as e

import streamlit as st
from lib import DATA, footer

BOWLING_TYPES = "Bowling type"


@st.cache_data(max_entries=1)
def load(mtime):
    return json.loads((DATA / "cheat_sheets.json").read_text())


def day(iso):
    d = date.fromisoformat(iso)
    return f"{d.day} {d:%b %Y}"


def nth(n):
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def num(v, fmt):
    return f"{v:.1f}%" if fmt == "%" else f"{v:.0f}%" if fmt == "%0" else f"{v:.{fmt}f}"


def ranked(card, stats):
    """Join a card's rows to the shared labels, best-placed first."""
    rows = [dict(stats[k], id=k, value=v, rank=r, pct=p, high=h, n=n) for k, (v, r, p, h, n) in card["stats"].items()]
    return sorted(rows, key=lambda s: (s["pct"], s["rank"]))


def tone(s):
    return "flat" if s["better"] == 0 else "good" if s["high"] else "bad"


def place(s):
    """('4th best of 137', 'Top 3%'), in words that fit whether high is good, bad or neither."""
    if s["better"] == 0:
        return f"{nth(s['rank'])} {'highest' if s['high'] else 'lowest'} of {s['of']}", f"{'Highest' if s['high'] else 'Lowest'} {s['pct']}%"
    return f"{nth(s['rank'])} {'best' if s['high'] else 'worst'} of {s['of']}", f"{'Top' if s['high'] else 'Bottom'} {s['pct']}%"


def row(value, label, sub="", tag="", kind="flat"):
    return (f"<div class='r'><b class='v {kind}'>{e(value)}</b><div class='m'><div class='l'>{e(label)}</div>"
            f"<div class='s'>{e(sub)}</div></div><b class='t {kind}'>{e(tag)}</b></div>")


def stat_row(s):
    where, tag = place(s)
    return row(num(s["value"], s["fmt"]), s["label"], f"{where} · average {num(s['avg'], s['fmt'])}", tag, tone(s))


def box(title, body, note=""):
    return f"<section><h4>{e(title)}{f' <span>{e(note)}</span>' if note else ''}</h4>{body}</section>"


def histogram(counts, hot, labels, what):
    top = max(counts) or 1
    bars = "".join(f"<i class='{'hot' if i == hot else ''}' style='height:{max(3, 100 * c / top):.0f}%' title='{c}'></i>" for i, c in enumerate(counts))
    return f"<div class='hist' role='img' aria-label='{e(what)}'><div class='bars'>{bars}</div><div class='ax'>{''.join(f'<span>{e(x)}</span>' for x in labels)}</div></div>"


def last_bars(values):
    top = max(values) or 1
    return "<div class='last'>" + "".join(f"<div><span>{v}</span><i style='height:{max(2, 58 * v / top):.0f}px'></i></div>" for v in values) + "</div>"


def median(v):
    v, n = sorted(v), len(v)
    m = (v[(n - 1) // 2] + v[n // 2]) / 2
    return f"{m:.0f}" if m == int(m) else f"{m:.1f}"


def duel(ds):
    times = {0: "out never", 1: "out once", 2: "out twice"}
    return [(d["name"], f"{d['r']} off {d['b']}, {times.get(d['o']) or 'out ' + str(d['o']) + ' times'}") for d in ds]


def pairs(left_title, left, right_title, right, none="No bowler with 25 or more balls"):
    side = lambda t, rows: f"<div><h4>{e(t)}</h4>" + ("".join(f"<div class='l'>{e(a)}</div><div class='s gap'>{e(b)}</div>" for a, b in rows) or f"<div class='s'>{e(none)}</div>") + "</div>"
    return f"<section class='two'>{side(left_title, left)}{side(right_title, right)}</section>"


def plan_box(p, label):
    return (f"<div class='plan'><span class='s'>{label}</span><div class='do'>{e(p['do'])}</div>"
            + (f"<div>{e(p['avoid'])}</div>" if p["avoid"] else "") + (f"<div class='s'>{e(p['note'])}</div>" if p["note"] else "") + "</div>")


def every_stat(rows):
    body = "".join(f"<tr><td>{e(s['label'])}</td><td>{num(s['value'], s['fmt'])}</td><td>{num(s['avg'], s['fmt'])}</td>"
                   f"<td class='{tone(s)}'>{e(place(s)[0])}</td><td>{'Yes' if s['repeats'] else 'No'}</td></tr>" for s in rows)
    return (f"<details><summary>All {len(rows)} ranked stats</summary><div class='wrap'><table><thead><tr><th>Stat</th><th>Value</th><th>Average</th><th>Rank</th>"
            f"<th>Repeats?</th></tr></thead><tbody>{body}</tbody></table></div></details>")


def shell(name, sub, big, big_label, hist, reach, plan, left, right, rows, unit="", plan_label="Plan"):
    cells = "".join(f"<div><b>{v}%</b><span>{k}+{unit}</span></div>" for k, v in reach.items())
    return (f"<article class='card'><header><div><h3>{e(name)}</h3><div class='s'>{e(sub)}</div></div><div class='big'><b>{e(big)}</b><div class='s'>{e(big_label)}</div></div>{hist}</header>"
            f"<div class='reach'>{cells}</div>{plan_box(plan, plan_label)}<div class='cols'><div>{left}</div><div>{right}</div></div>{every_stat(rows)}</article>")


def headlines(rows, how, own_panel):
    """Only stats that hold up from one period to the next may lead a card. own_panel: groups shown elsewhere on it."""
    lead = [s for s in rows if s["repeats"] and s["group"] not in own_panel and s["better"]]
    good, bad = [s for s in lead if s["high"] and s["pct"] <= 20][:5], [s for s in lead if not s["high"] and s["pct"] <= 20][:3]
    none = "<div class='s'>Nothing in the top or bottom fifth.</div>"
    return (box("Stands out for", "".join(map(stat_row, good)) or none) + box("Watch out for", "".join(map(stat_row, bad)) or none)
            + box("How the wickets fall", f"<div class='l'>{e(' · '.join(f'{k} {v}%' for k, v in how.items()))}</div>"))


def batter_card(name, c, stats):
    rows = ranked(c, stats)
    left = headlines(rows, c["how"], [BOWLING_TYPES])

    trs = ""
    for t in sorted(c["types"], key=lambda t: -t["edge"]):
        kind = ("good" if t["sr_good"] else "bad") if t.get("sr_pct", 99) <= 20 else "flat"
        tag = f"{'Top' if t['sr_good'] else 'Bottom'} {t['sr_pct']}%" if kind != "flat" else ""
        trs += (f"<tr><td>{e(t['type'])}{f'<small class={kind}>{tag}</small>' if tag else ''}</td><td class='{kind}'><b>{t['sr']:.0f}</b></td><td>{t['sr_avg']:.0f}</td>"
                f"<td>{'–' if t['bpd'] is None else format(t['bpd'], '.0f')}</td><td>{t['balls']}</td></tr>")
    right = box("By bowling type", "<div class='wrap'><table><thead><tr><th>Type</th><th>Strike rate</th><th>Average</th><th>Balls per wicket</th><th>Balls</th></tr></thead>"
                f"<tbody>{trs}</tbody></table></div><div class='s top'>Best scoring first, allowing for phase. Balls per wicket is a record only: it doesn't carry over by bowling type.</div>")
    right += box("Last 10 innings" if len(c["last"]) == 10 else "Last innings", last_bars(c["last"]) + f"<div class='s top'>Median {median(c['last'])}. Latest on {day(c['last_date'])}.</div>", "runs, latest on the right")
    right += pairs("Best v", duel(c["best"]), "Worst v", duel(c["worst"]))
    return shell(name, f"{c['sub']} · {c['innings']} T20 innings", f"{c['median']:g}", "Median score",
                 histogram(c["hist"], c["median_bin"], ["0", "50", "100+"], "Innings by score, in tens. The median is highlighted."), c["reach"], c["plan"], left, right, rows)


def bowler_card(name, c, stats):
    rows = ranked(c, stats)
    left = headlines(rows, c["how"], ["Phase", "Batter"])
    trs = ""
    for t in c["splits"]:
        kind = ("good" if t["good"] else "bad") if t.get("pct", 99) <= 20 else "flat"
        tag = f"<small class={kind}>{'Top' if t['good'] else 'Bottom'} {t['pct']}%</small>" if kind != "flat" else ""
        trs += (f"<tr><td>{e(t['type'])}{tag}</td><td class='{kind}'><b>{t['econ']:.2f}</b></td><td>{t['avg']:.2f}</td>"
                f"<td>{t['wkts']}</td><td>{t['balls']:,}</td></tr>")
    right = box("By phase and batter", "<div class='wrap'><table><thead><tr><th>Against</th><th>Economy</th><th>Average</th><th>Wickets</th><th>Balls</th></tr></thead>"
                f"<tbody>{trs}</tbody></table></div><div class='s top'>Wickets are a record only: how often a bowler takes them barely carries over. Economy does, except at the death.</div>")
    right += box("Last 10 matches" if len(c["last"]) == 10 else "Last matches",
                 last_bars(c["last"]) + f"<div class='s top'>Median {median(c['last'])}. Spells of two overs or more. Latest on {day(c['last_date'])}.</div>", "economy, latest on the right")
    right += pairs("Best v", duel(c["best"]), "Worst v", duel(c["worst"]), "No batter with 25 or more balls")
    return shell(name, f"{c['sub']} · {c['wkts']} wickets in {c['games']} T20s", f"{c['econ']:.2f}", "Economy",
                 histogram(c["hist"], c["median_bin"], ["<4", "9", "14+"], "Matches by economy, spells of two overs or more. The median is highlighted."), c["reach"], c["plan"], left, right, rows, " wkts", "Plan for the batting side")


def ground_card(name, c, stats):
    rows = ranked(c, stats)
    lead = [s for s in rows if s["repeats"] and s["pct"] <= 25][:6]
    left = box("Stands out for", "".join(map(stat_row, lead)) or "<div class='s'>Close to average on everything that carries over.</div>")
    body = row(f"{c['first']}–{c['chase']}", "Batting first v chasing, wins", f"Captains who win the toss field first {c['field']}% of the time" if c["field"] is not None else "")
    if c["top_chase"]:
        body += row(str(c["top_chase"]["runs"]), "Highest successful chase", f"{c['top_chase']['teams']}, {day(c['top_chase']['date'])}")
    if c["win_score"]:
        body += row(f"{c['win_score']:.0f}", "Average winning score batting first", f"Middle half of first innings: {c['middle'][0]} to {c['middle'][1]}")
    left += box("Bat first or chase?", body)
    trs = "".join(f"<tr><td>{e(t['type'])}</td><td><b>{t['econ']:.2f}</b></td><td>{format(t['avg'], '.2f') if 'avg' in t else '–'}</td><td>{t['w4']:.2f}</td><td>{t['balls']:,}</td></tr>" for t in c["types"])
    right = box("Pace or spin?", "<div class='wrap'><table><thead><tr><th>Type</th><th>Economy</th><th>Average</th><th>Wickets / 4 overs</th><th>Balls</th></tr></thead>"
                f"<tbody>{trs}</tbody></table></div><div class='s top'>Average is the mean of all ranked grounds.</div>")
    right += box("Last 10 first innings", last_bars(c["last"]) + f"<div class='s top'>Median {median(c['last'])}. Latest on {day(c['last_date'])}.</div>", "runs, latest on the right")
    right += pairs("Most runs", [(b["name"], f"{b['r']:,}, strike rate {b['sr']:.0f}") for b in c["bat"]], "Most wickets", [(b["name"], f"{b['w']}, economy {b['econ']:.2f}") for b in c["bowl"]])
    return shell(name, f"{c['sub']} · {c['games']} full T20 matches".strip(" ·"), f"{c['median']:.0f}", "Median first-innings score",
                 histogram(c["hist"], c["median_bin"], ["<110", "180", "250+"], "First innings by total, in tens. The median is highlighted."), c["reach"], c["plan"], left, right, rows)


CSS = """<style>
.stApp, [data-testid=stHeader] {background:#0c1411}
[data-testid=stHeader] *, .stApp [data-testid=stCaptionContainer], .stApp [data-testid=stCaptionContainer] a {color:#c3ccc7}
.stApp .block-container {padding:4.6rem 2.2rem 3rem}
.stApp [data-testid=stMultiSelect] [role=group]:has(input) {background:#0f1815; border-color:#3b4943}
.stApp [data-testid=stMultiSelect] input, .stApp [data-testid=stMultiSelect] button {color:#ecefe8}
.stApp [data-testid=stMultiSelect] input::placeholder {color:#97a49d}
.stApp [data-testid=stMultiSelect] [data-tag] {background:#24362f; color:#ecefe8}
.stApp [data-testid=stExpander] details {background:#131c18; border-color:#26332d}
.stApp [data-testid=stExpander] summary, .stApp [data-testid=stExpander] summary:is(:hover,:focus,:active) {background:#131c18}
.stApp [data-testid=stExpander] * {color:#dfe5e0}
.cs {--ink:#ecefe8; --mut:#97a49d; --line:#26332d; color:var(--ink); font-family:Archivo,system-ui,-apple-system,'Segoe UI',Roboto,sans-serif; font-size:13px; line-height:1.4; font-variant-numeric:tabular-nums}
.cs h1.h {font-size:28px !important; color:var(--ink); margin:0 0 4px; padding:0; letter-spacing:-.01em}
.cs p {color:var(--mut); font-size:14px; margin:0; max-width:46rem} .cs p b {color:var(--ink)}
.cs .key {display:flex; gap:16px; justify-content:flex-end; font-size:12px; font-weight:600}
.cs .good {color:#45b88e} .cs .bad {color:#e8785a} .cs .flat {color:var(--ink)}
.cs .grid {display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,540px),1fr)); gap:14px; align-items:start}
.cs .card {background:#131c18; border:1px solid var(--line); border-radius:10px; overflow:hidden}
.cs header {display:flex; gap:20px; align-items:center; padding:14px 16px; min-height:104px}
.cs header > div:first-child {flex:1 1 170px; min-width:0}
.cs h3 {font-size:22px; line-height:1.15; margin:0 0 4px; padding:0; color:var(--ink); font-weight:700; overflow-wrap:anywhere}
.cs h4 {font-size:13px; margin:0 0 8px; padding:0; color:var(--ink); font-weight:650} .cs h4 span {color:var(--mut); font-weight:400; font-size:12px; margin-left:4px}
.cs .big {width:92px; flex:none} .cs .big b {font-size:38px; line-height:1; font-weight:750}
.cs .s {color:var(--mut); font-size:12px} .cs .top {margin-top:8px}
.cs .hist {flex:1 1 200px; max-width:270px; min-width:130px} .cs .bars {display:flex; align-items:flex-end; gap:2px; height:52px}
.cs .bars i {flex:1; background:#3d6274; border-radius:2px 2px 0 0} .cs .bars i.hot {background:#ecefe0}
.cs .ax {display:flex; justify-content:space-between; color:var(--mut); font-size:11px; margin-top:4px}
.cs .reach {display:grid; grid-template-columns:repeat(4,1fr); border-top:1px solid var(--line); text-align:center}
.cs .reach div {padding:9px 0} .cs .reach div + div {border-left:1px solid var(--line)}
.cs .reach b {display:block; font-size:15px} .cs .reach span {color:var(--mut); font-size:12px}
.cs .plan {border-top:1px solid var(--line); background:#1a2822; padding:11px 16px 12px} .cs .plan .do {font-size:15px; font-weight:650; margin:1px 0 2px}
.cs .cols {display:grid; grid-template-columns:1fr 1fr; border-top:1px solid var(--line)} .cs .cols > div {min-width:0} .cs .cols > div + div {border-left:1px solid var(--line)}
.cs section {padding:13px 14px} .cs section + section {border-top:1px solid var(--line)}
.cs .r {display:flex; gap:8px; align-items:center; padding:7px 0} .cs .r + .r {border-top:1px solid var(--line)}
.cs .v {font-size:17px; width:54px; flex:none; white-space:nowrap} .cs .m {flex:1; min-width:0} .cs .t {font-size:12px; white-space:nowrap}
.cs .l {font-size:13px; font-weight:550} .cs .gap {margin-bottom:7px}
.cs .last {display:flex; gap:4px; align-items:flex-end; height:80px} .cs .last div {flex:1; text-align:center; font-size:11px; font-weight:600} .cs .last i {display:block; background:#6fbdf0; border-radius:2px 2px 0 0; margin-top:3px}
.cs .two {display:grid; grid-template-columns:1fr 1fr; gap:12px}
.cs .wrap {overflow-x:auto} .cs table {width:100%; border-collapse:collapse; font-size:12px; margin:0} .cs th {color:var(--mut); font-weight:500; text-align:right; vertical-align:bottom; line-height:1.2}
.cs th, .cs td {padding:5px 0 5px 5px; border:0; border-bottom:1px solid var(--line); text-align:right} .cs th:first-child, .cs td:first-child {text-align:left; padding-left:0} .cs th:not(:first-child) {width:1%; min-width:32px} .cs section td:first-child {min-width:88px} .cs details td {white-space:nowrap} .cs details td:first-child {white-space:normal} .cs tr:last-child td {border-bottom:0}
.cs details {border-top:1px solid var(--line); padding:0 16px} .cs summary {cursor:pointer; padding:13px 0; font-weight:650} .cs details .wrap {padding-bottom:12px}
.cs td small {display:block; font-size:11px; font-weight:600; line-height:1.2}
@media (max-width:640px) {.stApp .block-container {padding:4.6rem .8rem 3rem} .cs header {flex-wrap:wrap} .cs .cols {grid-template-columns:1fr} .cs .cols > div + div {border-left:0; border-top:1px solid var(--line)} .cs .key {justify-content:flex-start; flex-wrap:wrap}}
</style>"""

path = DATA / "cheat_sheets.json"
if not path.exists():
    st.info("No cheat sheets yet. Build them with `python metrics/cheat_sheets.py`, then reload.")
    st.stop()
book = load(path.stat().st_mtime)
meta, places = book["meta"], book["grounds"]
players = sorted(book["batters"].keys() | book["bowlers"].keys())

top = st.container()
pick_col, key_col = st.columns([3, 2], vertical_alignment="center")
picked = pick_col.multiselect("Players and grounds", players + sorted(places), default=["Travis Head", "Jasprit Bumrah", "Wankhede Stadium"], key="show",
                              placeholder="Find a player or ground", label_visibility="collapsed", bind="query-params", max_selections=12)
key_col.html("<div class='cs'><div class='key'><span class='good'>Strength</span><span class='bad'>Weakness</span><span>Tendency, neither good nor bad</span></div></div>")

who = f"{', '.join(map(e, picked[:-1]))} and {e(picked[-1])}" if len(picked) > 1 else e("".join(picked))
line = f"Where <b>{who}</b> {'each rank' if len(picked) > 1 else 'ranks'} highest and lowest." if picked else "Pick a player or a ground to see where they rank."
top.html(CSS + f"<div class='cs'><h1 class='h'>Cheat sheets</h1><p>{line} Matches since January 2022, up to {day(meta['latest'])}.</p></div>")
if picked:
    kinds = [("batters", "batter_stats", batter_card), ("bowlers", "bowler_stats", bowler_card), ("grounds", "ground_stats", ground_card)]
    # an all-rounder with enough balls in both gets both cards
    st.html("<div class='cs'><div class='grid'>" + "".join(draw(n, book[k][n], meta[labels]) for n in picked for k, labels, draw in kinds if n in book[k]) + "</div></div>")

p, w = meta["proof"], meta["bowl_proof"]
with st.expander("How far to trust this"):
    st.markdown(f"""
**The plan line was tested on matches it had not seen.** Batter plans were made with data up to June 2024, then checked against everything since.
- *Bowl this type:* right for {p['bowl']['right']}% of {p['bowl']['picks']} batters. They scored {-p['bowl']['got']:.1f} fewer runs per 100 balls than their norm. The forecast was {-p['bowl']['expected']:.1f}, so savings on the cards are scaled down to match.
- *Hold this type back:* right for {p['hold']['right']}% of {p['hold']['picks']} batters.
- *Getting out* more to one bowling type does not carry over (correlation {p['wicket_r']:.2f}), so no plan is based on it.

**Bowler plans were tested the same way.** Bowlers are compared with others in the same overs, league and year.
- *See these overs off:* right for {w['see']['right']}% of {w['see']['picks']} bowlers. They cost {-w['see']['got']:.1f} fewer runs per 100 balls than the usual bowler.
- *Attack these overs:* right for {w['attack']['right']}% of {w['attack']['picks']} bowlers, a small group. They cost {w['attack']['got']:.1f} more.
- *Send in left- or right-handers:* right for {w['hand']['right']}% of {w['hand']['picks']} bowlers. It comes from the bowling type. One bowler's own left/right record, once type is allowed for, does not carry over (correlation {w['own_hand_r']:.2f}).

**Headlines use only stats that repeat.** Each stat before July 2024 was compared with the same stat after it. Below a correlation of {meta['repeats']:.1f}, it stays in the full list and never leads a card. A ground's toss record and its lean to pace or spin both fail.

**What is covered.** {', '.join(f'{k} ({v})' for k, v in meta['leagues'].items())} matches. No SA20, PSL, BPL or LPL, and no Indian domestic cricket. Batters need {meta['min_balls']:,} balls, bowlers {meta['min_bowled']:,} and grounds {meta['min_games']} full matches.

**False shots** cover January 2022 to August 2024 only, and leave out the T20 Blast. **Bowling arm** is known for {meta['arm_cover']}% of pace balls; the rest are left out of the left-arm and right-arm rows.

**Rankings are not adjusted for the standard of the opposition.** Someone who plays mostly smaller nations in T20Is can rank above an IPL regular.
""")
footer()
