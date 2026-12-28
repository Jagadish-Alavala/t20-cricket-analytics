"""Attack vs. Defence (-2 to +2) matchup grading and 6-phase innings pacing."""
from __future__ import annotations

import numpy as np
import pandas as pd

SIX_PHASE_ORDER = [
    "1–4 (Early PP)",
    "5–6 (Late PP)",
    "7–9 (Early Mid)",
    "10–12 (Squeeze)",
    "13–16 (Launch)",
    "17–20 (Death)",
]

GRADE_LABELS = {
    2: "Excellent",
    1: "Good",
    0: "Average",
    -1: "Mediocre",
    -2: "Poor",
}

GRADE_ORDER = ["Poor", "Mediocre", "Average", "Good", "Excellent"]
GRADE_COLORS = ["#dc2626", "#f59e0b", "#e2e8f0", "#86efac", "#16a34a"]
GRADE_SHORT = {2: "Exc", 1: "Good", 0: "Avg", -1: "Med", -2: "Poor"}

BATTER_GRADE_NOTE = (
    "**Grade ranges (Empirical-Bayes shrunk):** "
    "**Attack** (`Shrunk RAA/100`): Excellent `≥ +14` · Good `+5 to +14` · Average `−5 to +5` · Mediocre `−14 to −5` · Poor `< −14`. "
    "**Defence** (`Shrunk WAA/100`, wickets kept above expected per 100b): Excellent `≥ +1.8` · Good `+0.6 to +1.8` · Average `−0.6 to +0.6` · Mediocre `−1.8 to −0.6` · Poor `< −1.8`. "
    "Weapons with `<15` balls are marked *Thin sample*."
)

BOWLER_GRADE_NOTE = (
    "**Grade ranges (Empirical-Bayes shrunk):** "
    "**Control** (`Shrunk RAA Saved/100`): Excellent `≥ +14` · Good `+5 to +14` · Average `−5 to +5` · Mediocre `−14 to −5` · Poor `< −14`. "
    "**Wicket Threat** (`Shrunk WAA/100`, wickets taken above expected per 100b): Excellent `≥ +1.8` · Good `+0.6 to +1.8` · Average `−0.6 to +0.6` · Mediocre `−1.8 to −0.6` · Poor `< −1.8`. "
    "Situations with `<15` balls are marked *Thin sample*."
)

WEAPON_ORDER = [
    "PP Pace (1–6)",
    "Middle Pace (7–15)",
    "Death Pace (16–20)",
    "Hard Lengths (BoL/Short)",
    "Slower / Cutters",
    "Away-Turning Spin",
    "Into-Batter Spin",
    "Off-Spin (OB)",
    "Left-Arm Orthodox (SLA)",
    "Leg-Spin (LB)",
    "Googly",
]


def assign_six_phase(balls_before: pd.Series) -> pd.Series:
    """Map 0-indexed legal balls_before (0..119) to 6 operational T20 phases."""
    ov = (balls_before.fillna(0).astype(int) // 6) + 1
    conds = [
        ov <= 4,
        ov <= 6,
        ov <= 9,
        ov <= 12,
        ov <= 16,
    ]
    return pd.Series(
        np.select(conds, SIX_PHASE_ORDER[:-1], default=SIX_PHASE_ORDER[-1]),
        index=balls_before.index,
    )


def _grade_value(val: float, cuts: tuple[float, float, float, float]) -> int:
    lo2, lo1, hi1, hi2 = cuts
    if val >= hi2:
        return 2
    if val >= hi1:
        return 1
    if val > lo1:
        return 0
    if val > lo2:
        return -1
    return -2


def tactical_read(att: int, dfn: int) -> str:
    """Plain-English coaching summary from the (Attack, Defence) grade pair."""
    if att >= 1 and dfn >= 1:
        return "Elite dominance" if (att == 2 or dfn == 2) else "Strong edge"
    if att >= 1 and dfn <= -1:
        return "Scores fast, gives chances"
    if att <= -1 and dfn >= 1:
        return "Survives, tied down"
    if att <= -1 and dfn <= -1:
        return "High vulnerability"
    if att >= 1 and dfn == 0:
        return "Positive scorer"
    if att <= -1 and dfn == 0:
        return "Struggles to score"
    if att == 0 and dfn >= 1:
        return "Solid survival"
    if att == 0 and dfn <= -1:
        return "Wicket-taking threat"
    return "Balanced matchup"


def _weapon_masks(df: pd.DataFrame, batter_hand: str | None) -> dict[str, pd.Series]:
    ov = (df["balls_before"].fillna(0).astype(int) // 6) + 1
    kind = df["kind"].astype(str).str.lower()
    style = df["style"].astype(str)
    length = df["length"].astype(str)
    var = df["variation"].astype(str)

    is_pace = kind == "pace"
    is_lhb = str(batter_hand or "").lower().startswith("l")
    away_styles = ["OB", "LWS"] if is_lhb else ["SLA", "LB"]
    into_styles = ["SLA", "LB"] if is_lhb else ["OB", "LWS"]

    return {
        "PP Pace (1–6)": is_pace & (ov <= 6),
        "Middle Pace (7–15)": is_pace & (ov >= 7) & (ov <= 15),
        "Death Pace (16–20)": is_pace & (ov >= 16),
        "Hard Lengths (BoL/Short)": is_pace & length.isin(["Back of length", "Short"]),
        "Slower / Cutters": is_pace & var.isin(["Slower ball", "Cutter"]),
        "Away-Turning Spin": style.isin(away_styles),
        "Into-Batter Spin": style.isin(into_styles),
        "Off-Spin (OB)": style == "OB",
        "Left-Arm Orthodox (SLA)": style == "SLA",
        "Leg-Spin (LB)": style == "LB",
        "Googly": var == "Googly",
    }


def attack_defence_matrix(
    df: pd.DataFrame,
    batter_hand: str | None = None,
    min_balls: int = 15,
    k_att: float = 25.0,
    k_def: float = 30.0,
) -> pd.DataFrame:
    """Build a batter's Attack vs. Defence (-2..+2 & Poor->Excellent) profile across 11 bowling weapons.

    Attack uses EB-shrunk RAA/100; Defence uses EB-shrunk WAA/100 (wickets kept above expected per 100 balls).
    """
    nw = df[df["wide"] == 0] if "wide" in df.columns else df
    if nw.empty:
        return pd.DataFrame()
    if batter_hand is None and "bat_hand" in nw.columns:
        m = nw["bat_hand"].dropna().mode()
        batter_hand = str(m.iloc[0]) if len(m) else "Right"

    masks = _weapon_masks(nw, batter_hand)
    rows = []
    for weapon in WEAPON_ORDER:
        sub = nw[masks[weapon]]
        n = len(sub)
        if n == 0:
            continue
        runs = int(sub["bat_runs"].sum())
        outs = int(sub["out"].sum())
        sr = 100.0 * runs / n
        avg = runs / outs if outs > 0 else np.nan
        dot_pct = 100.0 * float((sub["bat_runs"] == 0).mean())
        bnd_pct = 100.0 * float(sub["bat_runs"].isin([4, 6]).mean())
        raa_sum = float(sub["raa"].fillna(0.0).sum())
        waa_sum = float(sub["waa"].fillna(0.0).sum())

        shrunk_raa_100 = 100.0 * raa_sum / (n + k_att)
        shrunk_waa_100 = 100.0 * waa_sum / (n + k_def)

        if n >= min_balls:
            att_g = _grade_value(shrunk_raa_100, (-14.0, -5.0, 5.0, 14.0))
            def_g = _grade_value(shrunk_waa_100, (-1.8, -0.6, 0.6, 1.8))
            att_lbl = GRADE_LABELS[att_g]
            def_lbl = GRADE_LABELS[def_g]
            pair = f"{GRADE_SHORT[att_g]} / {GRADE_SHORT[def_g]}"
            read = tactical_read(att_g, def_g)
        else:
            att_g, def_g = np.nan, np.nan
            att_lbl = "Thin sample"
            def_lbl = "Thin sample"
            pair = "—"
            read = f"Thin sample (<{min_balls}b)"

        rows.append(
            {
                "Weapon": weapon,
                "Balls": n,
                "Runs": runs,
                "Outs": outs,
                "SR": round(sr, 1),
                "Avg": round(avg, 1) if pd.notna(avg) else np.nan,
                "Dot %": round(dot_pct, 1),
                "Bnd %": round(bnd_pct, 1),
                "Shrunk RAA/100": round(shrunk_raa_100, 1),
                "Shrunk WAA/100": round(shrunk_waa_100, 2),
                "Attack Score": att_g,
                "Defence Score": def_g,
                "Attack": att_lbl,
                "Defence": def_lbl,
                "A / D": pair,
                "Tactical Read": read,
            }
        )
    return pd.DataFrame(rows)


def six_phase_pacing(
    df: pd.DataFrame,
    innings_mode: str = "1st innings only",
    natural_entry_only: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Compute 6-phase T20 pacing table + First-10-balls / acceleration summary."""
    nw = df[df["wide"] == 0].copy() if "wide" in df.columns else df.copy()
    if innings_mode == "1st innings only":
        nw = nw[nw["innings"] == 1]
    elif innings_mode == "2nd innings (Chase)":
        nw = nw[nw["innings"] == 2]

    if nw.empty:
        return pd.DataFrame(), {}

    # Optional: filter out collapse rebuilds for middle-order batters (entry over >= 5)
    if natural_entry_only and "entry_ball" in nw.columns:
        med_entry_ov = (nw.groupby(["match_id", "innings"], observed=True)["entry_ball"].first().median() - 1) // 6 + 1
        if pd.notna(med_entry_ov) and med_entry_ov >= 6:
            nw = nw[((nw["entry_ball"] - 1) // 6 + 1) >= 6]

    if nw.empty:
        return pd.DataFrame(), {}

    nw["six_phase"] = assign_six_phase(nw["balls_before"])
    rows = []
    for ph in SIX_PHASE_ORDER:
        sub = nw[nw["six_phase"] == ph]
        n = len(sub)
        if n == 0:
            continue
        runs = int(sub["bat_runs"].sum())
        outs = int(sub["out"].sum())
        rows.append(
            {
                "Phase": ph,
                "Balls": n,
                "Share %": round(100.0 * n / len(nw), 1),
                "Runs": runs,
                "Outs": outs,
                "SR": round(100.0 * runs / n, 1),
                "Avg": round(runs / outs, 1) if outs > 0 else np.nan,
                "Dot %": round(100.0 * float((sub["bat_runs"] == 0).mean()), 1),
                "Bnd %": round(100.0 * float(sub["bat_runs"].isin([4, 6]).mean()), 1),
                "RAA/100": round(100.0 * float(sub["raa"].fillna(0.0).mean()), 1),
                "WAA/100": round(100.0 * float(sub["waa"].fillna(0.0).mean()), 2),
            }
        )

    # First-10-balls vs 11-20 vs 21+ pacing split
    b10 = nw[nw["ball_no"] <= 10]
    b11_20 = nw[(nw["ball_no"] >= 11) & (nw["ball_no"] <= 20)]
    b21 = nw[nw["ball_no"] >= 21]
    sr10 = 100.0 * b10["bat_runs"].sum() / len(b10) if len(b10) else np.nan
    sr11 = 100.0 * b11_20["bat_runs"].sum() / len(b11_20) if len(b11_20) else np.nan
    sr21 = 100.0 * b21["bat_runs"].sum() / len(b21) if len(b21) else np.nan
    meta = {
        "balls_total": len(nw),
        "sr_1_10": sr10,
        "b_1_10": len(b10),
        "sr_11_20": sr11,
        "b_11_20": len(b11_20),
        "sr_21_plus": sr21,
        "b_21_plus": len(b21),
    }
    return pd.DataFrame(rows), meta


def squad_weapon_matrix(
    df: pd.DataFrame,
    batters: list[str],
    min_balls: int = 15,
    weapons: list[str] | None = None,
) -> pd.DataFrame:
    """Compute Attack (-2..+2) and Defence (-2..+2) across a batting unit for shared weakness detection."""
    keep_weapons = weapons or [
        "PP Pace (1–6)",
        "Hard Lengths (BoL/Short)",
        "Death Pace (16–20)",
        "Slower / Cutters",
        "Away-Turning Spin",
        "Off-Spin (OB)",
        "Left-Arm Orthodox (SLA)",
        "Leg-Spin (LB)",
    ]
    nw = df[df["wide"] == 0] if "wide" in df.columns else df
    parts = []
    for bat in batters:
        sub = nw[nw["batter"] == bat]
        if sub.empty:
            continue
        mat = attack_defence_matrix(sub, min_balls=min_balls)
        if mat.empty:
            continue
        mat = mat[mat["Weapon"].isin(keep_weapons)].copy()
        mat.insert(0, "Batter", bat)
        parts.append(mat)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


BOWL_CONTEXT_ORDER = [
    "vs Right-Handers (RHB)",
    "vs Left-Handers (LHB)",
    "Powerplay (1–6)",
    "Middle Overs (7–15)",
    "Death Overs (16–20)",
    "Hard Lengths (BoL/Short)",
    "Good Length",
    "Full / Yorker",
    "Variations (Slower/Cutter/Googly)",
]


def bowler_tactical_read(ctrl: int, strike: int) -> str:
    if ctrl >= 1 and strike >= 1:
        return "Elite lock & strike" if (ctrl == 2 or strike == 2) else "Strong two-way weapon"
    if ctrl >= 1 and strike <= -1:
        return "Tight container, low threat"
    if ctrl <= -1 and strike >= 1:
        return "Strike bowler, leaks runs"
    if ctrl <= -1 and strike <= -1:
        return "Vulnerable phase / matchup"
    if ctrl >= 1 and strike == 0:
        return "Economical control"
    if ctrl <= -1 and strike == 0:
        return "Expensive vs par"
    if ctrl == 0 and strike >= 1:
        return "Wicket-taking edge"
    if ctrl == 0 and strike <= -1:
        return "Low wicket threat"
    return "League average"


def bowler_attack_defence_matrix(
    df: pd.DataFrame,
    min_balls: int = 15,
    k_ctrl: float = 25.0,
    k_wkt: float = 30.0,
) -> pd.DataFrame:
    """Build a bowler's Control (shrunk b_raa/100) vs. Wicket Threat (shrunk b_waa/100) matrix (-2..+2)."""
    if df.empty:
        return pd.DataFrame()
    ov = (df["balls_before"].fillna(0).astype(int) // 6) + 1
    hand = df["bat_hand"].astype(str)
    length = df["length"].astype(str)
    var = df["variation"].astype(str)

    masks = {
        "vs Right-Handers (RHB)": hand == "Right",
        "vs Left-Handers (LHB)": hand == "Left",
        "Powerplay (1–6)": ov <= 6,
        "Middle Overs (7–15)": (ov >= 7) & (ov <= 15),
        "Death Overs (16–20)": ov >= 16,
        "Hard Lengths (BoL/Short)": length.isin(["Back of length", "Short"]),
        "Good Length": length == "Good",
        "Full / Yorker": length.isin(["Full", "Yorker"]),
        "Variations (Slower/Cutter/Googly)": var.isin(["Slower ball", "Cutter", "Googly", "Carrom ball", "Slider/flipper", "Arm ball"]),
    }

    rows = []
    for ctx in BOWL_CONTEXT_ORDER:
        sub = df[masks[ctx]]
        nw = sub[sub["wide"] == 0] if "wide" in sub.columns else sub
        legal = int(sub["legal"].sum()) if "legal" in sub.columns else len(nw)
        n = len(nw)
        if n == 0 or legal == 0:
            continue
        runs = int(sub["conceded"].sum())
        wkts = int(sub["bowler_wkt"].sum())
        econ = 6.0 * runs / legal
        dot_pct = 100.0 * float((sub["conceded"] == 0).mean())
        bnd_pct = 100.0 * float(nw["bat_runs"].isin([4, 6]).mean()) if "bat_runs" in nw.columns else np.nan
        raa_sum = float(nw["b_raa"].fillna(0.0).sum())
        waa_sum = float(nw["b_waa"].fillna(0.0).sum())

        shrunk_ctrl = 100.0 * raa_sum / (n + k_ctrl)
        shrunk_wkt = 100.0 * waa_sum / (n + k_wkt)

        if n >= min_balls:
            c_g = _grade_value(shrunk_ctrl, (-14.0, -5.0, 5.0, 14.0))
            w_g = _grade_value(shrunk_wkt, (-1.8, -0.6, 0.6, 1.8))
            c_lbl = GRADE_LABELS[c_g]
            w_lbl = GRADE_LABELS[w_g]
            pair = f"{GRADE_SHORT[c_g]} / {GRADE_SHORT[w_g]}"
            read = bowler_tactical_read(c_g, w_g)
        else:
            c_g, w_g = np.nan, np.nan
            c_lbl, w_lbl, pair = "Thin sample", "Thin sample", "—"
            read = f"Thin sample (<{min_balls}b)"

        rows.append(
            {
                "Situation": ctx,
                "Balls": legal,
                "Runs": runs,
                "Wkts": wkts,
                "Econ": round(econ, 2),
                "Dot %": round(dot_pct, 1),
                "Bnd %": round(bnd_pct, 1) if pd.notna(bnd_pct) else np.nan,
                "Shrunk RAA/100": round(shrunk_ctrl, 1),
                "Shrunk WAA/100": round(shrunk_wkt, 2),
                "Control Score": c_g,
                "Wicket Score": w_g,
                "Control": c_lbl,
                "Wicket Threat": w_lbl,
                "C / W": pair,
                "Tactical Read": read,
            }
        )
    return pd.DataFrame(rows)


def bowler_six_phase_splits(
    df: pd.DataFrame,
    innings_mode: str = "Both innings",
) -> pd.DataFrame:
    """Compute 6-phase bowling table (1–4, 5–6, 7–9, 10–12, 13–16, 17–20)."""
    sub_all = df.copy()
    if innings_mode == "1st innings only":
        sub_all = sub_all[sub_all["innings"] == 1]
    elif innings_mode == "2nd innings (Defending)":
        sub_all = sub_all[sub_all["innings"] == 2]
    if sub_all.empty:
        return pd.DataFrame()

    sub_all["six_phase"] = assign_six_phase(sub_all["balls_before"])
    tot_legal = max(int(sub_all["legal"].sum()), 1)
    rows = []
    for ph in SIX_PHASE_ORDER:
        s = sub_all[sub_all["six_phase"] == ph]
        legal = int(s["legal"].sum())
        if legal == 0:
            continue
        nw = s[s["wide"] == 0] if "wide" in s.columns else s
        runs = int(s["conceded"].sum())
        wkts = int(s["bowler_wkt"].sum())
        rows.append(
            {
                "Phase": ph,
                "Legal Balls": legal,
                "Share %": round(100.0 * legal / tot_legal, 1),
                "Runs": runs,
                "Wkts": wkts,
                "Econ": round(6.0 * runs / legal, 2),
                "Dot %": round(100.0 * float((s["conceded"] == 0).mean()), 1),
                "Bnd %": round(100.0 * float(nw["bat_runs"].isin([4, 6]).mean()), 1) if len(nw) else np.nan,
                "RAA Saved/100": round(100.0 * float(nw["b_raa"].fillna(0.0).mean()), 1) if len(nw) else np.nan,
                "WAA/100": round(100.0 * float(nw["b_waa"].fillna(0.0).mean()), 2) if len(nw) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def classify_batter_roles(swm_df: pd.DataFrame, bat_meta_df: pd.DataFrame) -> pd.DataFrame:
    """Classify each batter's matchup archetype, primary trap weapon, strength, and role-slotting verdict."""
    if bat_meta_df.empty:
        return pd.DataFrame()
    valid = swm_df.dropna(subset=["Attack Score", "Defence Score"]) if not swm_df.empty else pd.DataFrame()
    rows = []
    for _, br in bat_meta_df.iterrows():
        bat = br["Batter"]
        hand = br.get("Hand", "–")
        entry = br.get("Entry over")
        sub = valid[valid["Batter"] == bat] if not valid.empty else pd.DataFrame()
        if sub.empty:
            rows.append({
                "Batter": bat, "Hand": hand, "Entry Over": entry,
                "Matchup Archetype": "Thin weapon sample",
                "Primary Strength": "—", "Primary Trap": "—",
                "Deployment / Exploit Plan": "Collect more balls before locking matchup rules",
            })
            continue

        scores = sub.set_index("Weapon")[["Attack Score", "Defence Score", "A / D", "Shrunk RAA/100"]]
        comb = scores["Attack Score"] + scores["Defence Score"]

        def _get_comb(w):
            return float(comb.loc[w]) if w in comb.index else np.nan

        def _get_att(w):
            return float(scores.loc[w, "Attack Score"]) if w in scores.index else np.nan

        spin_vals = [v for v in [_get_comb("Away-Turning Spin"), _get_comb("Off-Spin (OB)"), _get_comb("Left-Arm Orthodox (SLA)"), _get_comb("Leg-Spin (LB)")] if pd.notna(v)]
        hard_vals = [v for v in [_get_comb("Hard Lengths (BoL/Short)"), _get_comb("Death Pace (16–20)")] if pd.notna(v)]
        spin_c = float(np.mean(spin_vals)) if spin_vals else np.nan
        hard_c = float(np.mean(hard_vals)) if hard_vals else np.nan
        pp_att = _get_att("PP Pace (1–6)")
        mean_att = float(scores["Attack Score"].mean())
        mean_def = float(scores["Defence Score"].mean())

        best_w = comb.idxmax()
        worst_w = comb.idxmin()
        best_lbl = f"{best_w} ({scores.loc[best_w, 'A / D']})"
        worst_lbl = f"{worst_w} ({scores.loc[worst_w, 'A / D']})"

        if pd.notna(spin_c) and spin_c >= 0.75 and (pd.isna(hard_c) or hard_c <= -0.5):
            arch = "Spin Destroyer"
            if pd.notna(entry) and entry >= 12:
                plan = f"Mis-slotted late (Ov {int(entry)}): promote to No. 4/5 vs spin (Ov 7–14); opponents should attack with {worst_w}"
            else:
                plan = f"Keep in Overs 7–14 vs spin; opponents should pin him down with {worst_w}"
        elif pd.notna(hard_c) and hard_c >= 0.75 and (pd.isna(spin_c) or spin_c <= 0.0):
            arch = "Pace & Hard-Length Enforcer"
            plan = f"Save for Launch/Death (Overs 13–20); opponents should take pace off or use {worst_w}"
        elif pd.notna(pp_att) and pp_att >= 1.0 and (pd.notna(entry) and entry <= 4):
            arch = "Powerplay Attacker"
            plan = f"Maximize Overs 1–6 vs pace; opponents should test him with {worst_w}"
        elif mean_def >= 0.5 and mean_att <= -0.25:
            arch = "Defensive Anchor (Low Strike)"
            plan = f"Survives without hurting; squeeze dot balls via {worst_w} to force high-risk shots"
        elif mean_att >= 0.5 and mean_def >= 0.25:
            arch = "Complete All-Phase Batter"
            plan = f"True 1–5 anchor-attacker; isolate weakest pocket ({worst_w}) rather than generic plans"
        else:
            arch = "Matchup-Sensitive Batter"
            plan = f"Protect from {worst_w}; feed preferred matchup ({best_w})"

        rows.append({
            "Batter": bat,
            "Hand": hand,
            "Entry Over": int(entry) if pd.notna(entry) else None,
            "Matchup Archetype": arch,
            "Primary Strength": best_lbl,
            "Primary Trap": worst_lbl,
            "Deployment / Exploit Plan": plan,
        })
    return pd.DataFrame(rows)


def squad_structural_audit(
    bat_meta_df: pd.DataFrame,
    bowl_meta_df: pd.DataFrame,
    swm_df: pd.DataFrame,
) -> pd.DataFrame:
    """Audit a squad against the 6 'Profile, Not Player' T20 structural requirements."""
    checks = []
    valid = swm_df.dropna(subset=["Attack Score", "Defence Score"]) if not swm_df.empty else pd.DataFrame()

    if not bat_meta_df.empty:
        ordered = bat_meta_df.sort_values("Entry over", na_position="last").reset_index(drop=True)
        top5 = ordered.head(5)
        lhbs = top5[top5["Hand"] == "LHB"]["Batter"].tolist()
        n_lhb = len(lhbs)
        st1 = "Pass" if n_lhb >= 2 else ("Caution" if n_lhb == 1 else "LACK")
        checks.append({
            "Structural Check": "1. Top-5 Left-Hander Density",
            "Status": st1,
            "Observed Profile": f"{n_lhb} LHB(s) in Top 5" + (f" ({', '.join(lhbs)})" if lhbs else " (all right-handers)"),
            "Tactical Implication": (
                "Disrupts away-spin stacking across Powerplay & Middle."
                if n_lhb >= 2 else
                "Opponents can stack SLA + Leg-Spin uninterrupted through Overs 7–15."
            ),
        })

        top2 = ordered.head(2)["Batter"].tolist()
        if not valid.empty and top2:
            pp_sub = valid[(valid["Batter"].isin(top2)) & (valid["Weapon"] == "PP Pace (1–6)")]
            weak_pp = pp_sub[(pp_sub["Attack Score"] <= -1) | (pp_sub["Defence Score"] <= -1)]["Batter"].tolist()
            if len(pp_sub) == 0:
                st2, obs2, imp2 = "Caution", f"Thin PP Pace sample for {', '.join(top2)}", "Verify new-ball pace survival on video."
            elif len(weak_pp) == 0:
                st2, obs2, imp2 = "Pass", f"No PP Pace vulnerability among {', '.join(top2)}", "Opening pair handles new-ball pace cleanly."
            elif len(weak_pp) == 1:
                st2, obs2, imp2 = "Caution", f"1 opener vulnerable vs PP Pace ({weak_pp[0]})", f"Partner must absorb new-ball strike; opponents should target {weak_pp[0]} early."
            else:
                st2, obs2, imp2 = "LACK", f"Both openers weak vs PP Pace ({', '.join(weak_pp)})", "High early-wicket risk — opponents should bowl 4–5 overs of pace up front."
            checks.append({
                "Structural Check": "2. Opening Pair vs. PP Pace (1–6)",
                "Status": st2, "Observed Profile": obs2, "Tactical Implication": imp2,
            })

        if not valid.empty:
            aw_sub = valid[valid["Weapon"] == "Away-Turning Spin"]
            aw_weak = aw_sub[(aw_sub["Attack Score"] <= -1) | (aw_sub["Defence Score"] <= -1)]["Batter"].tolist()
            st3 = "Pass" if len(aw_weak) <= 1 else ("Caution" if len(aw_weak) == 2 else "LACK")
            checks.append({
                "Structural Check": "3. Away-Turning Spin Resistance",
                "Status": st3,
                "Observed Profile": f"{len(aw_weak)} of {len(aw_sub)} batters Mediocre/Poor vs Away Spin" + (f" ({', '.join(aw_weak)})" if aw_weak else ""),
                "Tactical Implication": (
                    "Balanced unit — isolated flaw won't break the innings on flat decks."
                    if len(aw_weak) <= 1 else
                    "Shared away-spin flaw — opponents can lock down Overs 7–15 with turning-away spin."
                ),
            })

        lower = ordered.iloc[4:7]["Batter"].tolist() if len(ordered) >= 5 else ordered.tail(2)["Batter"].tolist()
        if not valid.empty and lower:
            hd = valid[(valid["Batter"].isin(lower)) & (valid["Weapon"].isin(["Hard Lengths (BoL/Short)", "Death Pace (16–20)"]))]
            hd_weak = sorted(hd[(hd["Attack Score"] <= -1) | (hd["Defence Score"] <= -1)]["Batter"].unique().tolist())
            st4 = "Pass" if len(hd_weak) == 0 else ("Caution" if len(hd_weak) == 1 else "LACK")
            checks.append({
                "Structural Check": "4. Lower-Middle (Nos. 5–7) vs. Hard Lengths & Death Pace",
                "Status": st4,
                "Observed Profile": f"{len(hd_weak)} of {len(lower)} lower-middle batters weak vs Hard/Death Pace" + (f" ({', '.join(hd_weak)})" if hd_weak else ""),
                "Tactical Implication": (
                    "True pace-hitting depth through No. 7 — no hidden subcontinental long tail."
                    if len(hd_weak) == 0 else
                    "Hidden long-tail risk — opponents can hold back hit-the-deck pace for Overs 14–20."
                ),
            })

    if not bowl_meta_df.empty:
        styles = set(bowl_meta_df["Style"].dropna().tolist())
        turns_away_rhb = bool(styles & {"SLA", "LB"})
        turns_away_lhb = bool(styles & {"OB", "LWS"})
        n_spinners = int(bowl_meta_df["Style"].isin(["OB", "LB", "SLA", "LWS"]).sum())
        if turns_away_rhb and turns_away_lhb and n_spinners >= 2:
            st5, obs5, imp5 = "Pass", f"{n_spinners} spinners turning both ways ({', '.join(sorted(styles - {'Pace', '–'}))})", "Covers both RHB and LHB matchups through Overs 7–15."
        elif n_spinners >= 2:
            st5, obs5, imp5 = "Caution", f"{n_spinners} spinners, single turn direction ({', '.join(sorted(styles - {'Pace', '–'}))})", "Vulnerable if opposition stacks batters matching the turn direction."
        else:
            st5, obs5, imp5 = "LACK", f"Only {n_spinners} frontline spinner(s) selected", "Innings resurrections happen most often against attacks lacking 8 overs of complementary spin."
        checks.append({
            "Structural Check": "5. Complementary Spin Variety (Both Directions)",
            "Status": st5, "Observed Profile": obs5, "Tactical Implication": imp5,
        })

        death_ok = bowl_meta_df[(bowl_meta_df["Death%"] >= 20) & (bowl_meta_df["RAA saved/100"] >= 0)]["Bowler"].tolist()
        pp_ok = bowl_meta_df[(bowl_meta_df["PP%"] >= 25) & (bowl_meta_df["RAA saved/100"] >= 0)]["Bowler"].tolist()
        st6 = "Pass" if (len(death_ok) >= 2 and len(pp_ok) >= 2) else ("Caution" if (len(death_ok) >= 1 and len(pp_ok) >= 1) else "LACK")
        checks.append({
            "Structural Check": "6. Frontline Powerplay & Death Bowling Coverage",
            "Status": st6,
            "Observed Profile": f"PP positive: {len(pp_ok)} ({', '.join(pp_ok[:3]) or 'None'}) · Death positive: {len(death_ok)} ({', '.join(death_ok[:3]) or 'None'})",
            "Tactical Implication": (
                "Balanced bookend overs without forcing middle-overs bowlers into Death."
                if st6 == "Pass" else
                "Bookend gap — vulnerable in PP or Overs 17–20 when chasing/defending on flat decks."
            ),
        })

    return pd.DataFrame(checks)


def bowler_vs_xi_traps(
    swm_df: pd.DataFrame,
    bowl_meta_df: pd.DataFrame,
    bat_meta_df: pd.DataFrame,
) -> pd.DataFrame:
    """Cross-match each selected bowler against the batting XI to name exact target batters and danger matchups."""
    if bowl_meta_df.empty or bat_meta_df.empty:
        return pd.DataFrame()
    valid = swm_df.dropna(subset=["Attack Score", "Defence Score"]) if not swm_df.empty else pd.DataFrame()
    style_to_weapon = {
        "OB": "Off-Spin (OB)",
        "SLA": "Left-Arm Orthodox (SLA)",
        "LB": "Leg-Spin (LB)",
    }

    rows = []
    for _, bo in bowl_meta_df.iterrows():
        bname = bo["Bowler"]
        st_name = bo["Style"]
        pp_p, mid_p, d_p = float(bo["PP%"]), float(bo["Mid%"]), float(bo["Death%"])
        primary_phase = "Powerplay" if pp_p >= max(mid_p, d_p) else ("Death" if d_p >= max(pp_p, mid_p) else "Middle")

        rhb_r = bo.get("vs RHB RAA/100", np.nan)
        lhb_r = bo.get("vs LHB RAA/100", np.nan)
        if pd.notna(rhb_r) and pd.notna(lhb_r):
            hand_edge = "Prefers RHB" if rhb_r - lhb_r >= 6 else ("Prefers LHB" if lhb_r - rhb_r >= 6 else "Hand-neutral")
        else:
            hand_edge = "—"

        targets, dangers = [], []
        if not valid.empty:
            if st_name in style_to_weapon:
                w_sub = valid[valid["Weapon"] == style_to_weapon[st_name]]
            elif st_name == "LWS":
                w_sub = valid[valid["Weapon"] == "Away-Turning Spin"]
            else:
                w_key = "PP Pace (1–6)" if primary_phase == "Powerplay" else ("Death Pace (16–20)" if primary_phase == "Death" else "Hard Lengths (BoL/Short)")
                w_sub = valid[valid["Weapon"] == w_key]

            for _, wr in w_sub.iterrows():
                comb = wr["Attack Score"] + wr["Defence Score"]
                tag = f"{wr['Batter']} ({wr['A / D']})"
                if comb <= -1:
                    targets.append((comb, tag))
                elif comb >= 2:
                    dangers.append((comb, tag))

        targets.sort(key=lambda x: x[0])
        dangers.sort(key=lambda x: -x[0])

        rows.append({
            "Bowler": bname,
            "Style": st_name,
            "Primary Phase": primary_phase,
            "Hand Edge": hand_edge,
            "RAA Saved/100": bo["RAA saved/100"],
            "Best Targets (Bowl At)": ", ".join(t for _, t in targets[:3]) if targets else "No clear weak target",
            "Danger Matchups (Hold Back)": ", ".join(d for _, d in dangers[:3]) if dangers else "No extreme threat",
        })
    return pd.DataFrame(rows)


PXIB_ORDER = [
    "Steal (<₹3.4Cr)",
    "Budget (₹3.4–5.2Cr)",
    "Starter / PXIB (₹5.2–10.4Cr)",
    "PXIB+ (₹10.4–15.6Cr)",
    "Impact (>₹15.6Cr)",
]


def pxib_tier(price_cr: float) -> str:
    """Classify auction price against the ₹10.4 Cr Playing-XI Baseline (PXIB-Rate on ₹120–125 Cr purse)."""
    if pd.isna(price_cr):
        return "Unpriced"
    p = float(price_cr)
    if p < 3.4:
        return PXIB_ORDER[0]
    if p < 5.2:
        return PXIB_ORDER[1]
    if p <= 10.4:
        return PXIB_ORDER[2]
    if p <= 15.6:
        return PXIB_ORDER[3]
    return PXIB_ORDER[4]


def role_difficulty_flag(slot: str, price_cr: float, evidence_tier: str) -> str:
    """Flag overpriced high-difficulty roles vs Steal/Budget value picks (economics of youth & thin evidence)."""
    ev = str(evidence_tier or "")
    sl = str(slot or "")
    thin = any(k in ev.lower() for k in ("thin", "domestic", "low", "uncapped", "tier_3", "tier 3"))
    hard_role = sl in ("Pace", "Dual", "WK")
    if thin and price_cr >= 5.2 and hard_role:
        return "High risk: thin sample above Budget in hard role"
    if thin and price_cr < 3.4:
        return "Smart Steal: low-cost upside pick"
    if price_cr > 15.6:
        return "Marquee bet: verify availability & ceiling"
    if price_cr < 5.2:
        return "Budget / Steal efficiency"
    return "Standard Starter / PXIB band"


def additive_match_projection(
    venue_par: float,
    dew_shift_rpo: float,
    bat_df: pd.DataFrame,
    bowl_df: pd.DataFrame,
    audit_df: pd.DataFrame,
) -> tuple[dict, pd.DataFrame]:
    """Interpretable additive 1st-innings score projection & Bat-First vs Chase win probabilities."""
    # Batting unit modifier: top-5 quality + lower-middle depth + LHB variety
    bat_top5_mod = 0.0
    bat_depth_mod = 0.0
    bat_var_mod = 0.0
    if not bat_df.empty:
        ord_b = bat_df.sort_values("Entry over", na_position="last")
        top5 = ord_b.head(5)
        lower = ord_b.iloc[5:8]
        # Each +10 RAA/100 across 90 balls ≈ +9 runs; shrink 0.65 for single-match regression
        bat_top5_mod = float(np.clip(top5["RAA/100"].mean() * 0.60, -18.0, 18.0))
        if not lower.empty:
            bat_depth_mod = float(np.clip(lower["RAA/100"].mean() * 0.25, -8.0, 8.0))
        n_lhb = int((top5["Hand"] == "LHB").sum())
        bat_var_mod = 3.0 if n_lhb >= 2 else (0.0 if n_lhb == 1 else -3.0)

    # Bowling unit modifier (positive = stronger bowling unit reduces projected batting score)
    bowl_qual_mod = 0.0
    bowl_struct_mod = 0.0
    if not bowl_df.empty:
        top5_w = bowl_df.sort_values("Balls", ascending=False).head(5)
        bowl_qual_mod = float(np.clip(top5_w["RAA saved/100"].mean() * 0.65, -18.0, 18.0))
        if not audit_df.empty:
            st_map = dict(zip(audit_df["Structural Check"], audit_df["Status"]))
            spin_s = st_map.get("5. Complementary Spin Variety (Both Directions)", "Caution")
            book_s = st_map.get("6. Frontline Powerplay & Death Bowling Coverage", "Caution")
            bowl_struct_mod = (2.5 if spin_s == "Pass" else (-2.5 if spin_s == "LACK" else 0.0)) + (
                2.5 if book_s == "Pass" else (-2.5 if book_s == "LACK" else 0.0)
            )

    bat_total_mod = bat_top5_mod + bat_depth_mod + bat_var_mod
    bowl_total_mod = bowl_qual_mod + bowl_struct_mod
    proj_1st = float(np.clip(venue_par + bat_total_mod - bowl_total_mod, 115.0, 245.0))

    # Dew-adjusted chase par: positive dew_shift_rpo helps the chasing side (each +0.25 RPO ≈ +5 runs easier chase)
    dew_runs = float(np.clip(dew_shift_rpo * 12.0, -14.0, 14.0))
    net_bat1_edge = (proj_1st - venue_par) - dew_runs
    # Calibrated logistic conversion (scale ≈ 16 runs per logit unit in T20)
    wp_bat1 = float(1.0 / (1.0 + np.exp(-net_bat1_edge / 16.0)))
    wp_chase = 1.0 - wp_bat1
    fav_wp = max(wp_bat1, wp_chase)
    conf = "Strong" if fav_wp >= 0.68 else ("Moderate" if fav_wp >= 0.58 else "Lean")
    fav_side = "Batting 1st" if wp_bat1 >= wp_chase else "Chasing (Bat 2nd)"

    waterfall = pd.DataFrame([
        {"Component": "Venue 1st-Inns Anchor", "Runs": round(venue_par, 1), "Explanation": "Calibrated ground par baseline"},
        {"Component": "+ Batting Top-5 Quality", "Runs": round(bat_top5_mod, 1), "Explanation": "Mean RAA/100 of top-5 batters (regressed for single match)"},
        {"Component": "+ Lower-Middle Depth (6–7)", "Runs": round(bat_depth_mod, 1), "Explanation": "Finishing depth RAA/100 contribution"},
        {"Component": "+ Handedness Variety (Top-5 LHB)", "Runs": round(bat_var_mod, 1), "Explanation": "+3r for ≥2 LHBs in Top 5, 0r for 1, −3r for all-RHB"},
        {"Component": "− Bowling Unit Quality", "Runs": round(-bowl_qual_mod, 1), "Explanation": "Top-5 bowlers' RAA saved/100 against the batting unit"},
        {"Component": "− Spin Variety & Bookend Balance", "Runs": round(-bowl_struct_mod, 1), "Explanation": "Complementary spin + PP/Death frontline structure"},
        {"Component": "= Projected 1st-Innings Total", "Runs": round(proj_1st, 1), "Explanation": f"Dew chase edge: {dew_runs:+.1f} r ({dew_shift_rpo:+.2f} RPO) → {fav_side} {100*fav_wp:.1f}% ({conf})"},
    ])
    summary = {
        "venue_par": round(venue_par, 1),
        "bat_mod": round(bat_total_mod, 1),
        "bowl_mod": round(bowl_total_mod, 1),
        "proj_1st": round(proj_1st, 1),
        "dew_runs": round(dew_runs, 1),
        "wp_bat1_pct": round(100.0 * wp_bat1, 1),
        "wp_chase_pct": round(100.0 * wp_chase, 1),
        "confidence": conf,
        "fav_side": fav_side,
    }
    return summary, waterfall


# ---------------------------------------------------------------- 6 New 2025–2026 Franchise Modules

SFRO_ORDER = [
    "S · Franchise Cornerstone",
    "A · Elite Starter",
    "B · Strong Starter",
    "C · Solid XI",
    "D · Squad / Matchup",
    "E · Depth / Backup",
    "F · Replacement / Fringe",
]


def sfro_tier(war_ce: float) -> str:
    """Map risk-adjusted WAR (war_ce) into 7 S-FRO draft tiers instead of noisy 1..N rankings."""
    if pd.isna(war_ce):
        return SFRO_ORDER[-1]
    w = float(war_ce)
    if w >= 0.85:
        return SFRO_ORDER[0]
    if w >= 0.55:
        return SFRO_ORDER[1]
    if w >= 0.32:
        return SFRO_ORDER[2]
    if w >= 0.15:
        return SFRO_ORDER[3]
    if w >= 0.02:
        return SFRO_ORDER[4]
    if w >= -0.10:
        return SFRO_ORDER[5]
    return SFRO_ORDER[6]


def cap_risk_label(price_cr: float, purse_cr: float = 120.0) -> tuple[float, str]:
    """Price as % of salary cap and structural risk label ('Risk is relative to price')."""
    if pd.isna(price_cr) or purse_cr <= 0:
        return 0.0, "Unpriced"
    pct = 100.0 * float(price_cr) / float(purse_cr)
    if pct < 2.0:
        return round(pct, 1), "Zero structural risk (<2% cap)"
    if pct < 5.0:
        return round(pct, 1), "Low risk (2–5% cap)"
    if pct < 10.0:
        return round(pct, 1), "Managed starter (5–10% cap)"
    if pct < 14.0:
        return round(pct, 1), "High exposure (10–14% cap)"
    return round(pct, 1), "Franchise-defining (>14% cap)"


def death_hitting_gate(sr: float, avg: float, balls: int) -> str:
    """Dual-threshold Death-Hitting Gate: SR >= 180 AND Avg >= 25 (exposes the hollow high-SR trap)."""
    if balls < 25 or pd.isna(sr):
        return "Thin sample (<25b)"
    avg_ok = pd.isna(avg) or avg >= 25.0  # unbeaten high-SR cameo with 0 outs passes average gate
    if sr >= 180.0 and avg_ok:
        return "True Death Finisher (SR≥180 & Avg≥25)"
    if sr >= 175.0 and pd.notna(avg) and avg < 20.0:
        return "Hollow High-SR Trap (Avg < 20)"
    if pd.notna(avg) and avg >= 25.0 and sr >= 155.0:
        return "Reliable Finisher (Avg≥25, SR 155–179)"
    if sr < 155.0 and avg_ok:
        return "Steady Accumulator (Low Death SR)"
    return "Below Death Bar"


ENTRY_SLOT_ORDER = [
    "Top Order (Ov 1–4)",
    "No. 3–4 (Ov 5–9)",
    "Middle / No. 5–6 (Ov 10–14)",
    "Death / No. 7+ (Ov 15–20)",
]


def positional_entry_split(df: pd.DataFrame) -> pd.DataFrame:
    """Split a batter's performance by entry-over window to expose role-slot deltas (e.g., No.3/4 vs No.5+)."""
    nw = df[df["wide"] == 0].copy() if "wide" in df.columns else df.copy()
    if nw.empty or "entry_ball" not in nw.columns:
        return pd.DataFrame()

    eov = ((nw["entry_ball"].fillna(1).astype(int) - 1) // 6) + 1
    nw["entry_slot"] = np.select(
        [eov <= 4, eov <= 9, eov <= 14],
        ENTRY_SLOT_ORDER[:-1],
        default=ENTRY_SLOT_ORDER[-1],
    )
    rows = []
    for slot in ENTRY_SLOT_ORDER:
        sub = nw[nw["entry_slot"] == slot]
        n = len(sub)
        if n == 0:
            continue
        inns = int(sub.groupby(["match_id", "innings"], observed=True).ngroups)
        runs = int(sub["bat_runs"].sum())
        outs = int(sub["out"].sum())
        rows.append({
            "Entry Slot": slot,
            "Inns": inns,
            "Balls": n,
            "Runs": runs,
            "Outs": outs,
            "Avg": round(runs / outs, 1) if outs > 0 else np.nan,
            "SR": round(100.0 * runs / n, 1),
            "Dot %": round(100.0 * float((sub["bat_runs"] == 0).mean()), 1),
            "Bnd %": round(100.0 * float(sub["bat_runs"].isin([4, 6]).mean()), 1),
            "RAA/100": round(100.0 * float(sub["raa"].fillna(0.0).mean()), 1),
            "WAA/100": round(100.0 * float(sub["waa"].fillna(0.0).mean()), 2),
        })
    return pd.DataFrame(rows)


def contextual_form_signal(df: pd.DataFrame, side: str = "batter", window: int = 10) -> dict:
    """3-Tier Contextual Form Signal (GREEN / YELLOW / RED) using spike-trimmed rolling match Impact.

    Compares the player's last `window` innings (trimmed mean dropping single highest/lowest spike)
    against both zero (league context par) and their full-sample baseline.
    """
    if df.empty:
        return {"status": "YELLOW", "label": "Thin sample", "recent_imp": np.nan, "base_imp": np.nan, "inns": 0, "note": "No innings in scope"}

    imp_col = "impact" if side == "batter" else "b_impact"
    nw = df[df["wide"] == 0] if "wide" in df.columns else df
    if nw.empty or imp_col not in nw.columns:
        return {"status": "YELLOW", "label": "Thin sample", "recent_imp": np.nan, "base_imp": np.nan, "inns": 0, "note": "Missing impact data"}

    sort_cols = [c for c in ("year", "match_id", "innings") if c in nw.columns]
    inns_df = (
        nw.groupby(["match_id", "innings"], observed=True, sort=False)
        .agg(year=("year", "first") if "year" in nw.columns else ("match_id", "size"),
             imp=(imp_col, "sum"), balls=(imp_col, "size"))
        .reset_index()
    )
    if "year" in nw.columns:
        inns_df = inns_df.sort_values(["year", "match_id", "innings"]).reset_index(drop=True)
    n_inns = len(inns_df)
    if n_inns < 4:
        return {"status": "YELLOW", "label": "Thin sample (<4 inns)", "recent_imp": float(inns_df["imp"].mean()), "base_imp": float(inns_df["imp"].mean()), "inns": n_inns, "note": "Need ≥4 innings for form signal"}

    recent = inns_df.tail(window)["imp"].to_numpy(dtype=float)
    base_imp = float(inns_df["imp"].mean())
    # Spike-trimmed mean: drop max and min when >=6 innings so one fluke innings cannot mask a cold streak
    if len(recent) >= 6:
        sr_vals = np.sort(recent)
        trimmed = float(sr_vals[1:-1].mean())
        raw_mean = float(recent.mean())
        spike_gap = abs(raw_mean - trimmed)
    else:
        trimmed = float(np.median(recent))
        raw_mean = float(recent.mean())
        spike_gap = abs(raw_mean - trimmed)

    # Thresholds: +2.0 runs/inns trimmed Impact = GREEN; <= -2.0 = RED; else YELLOW
    if trimmed >= 2.0 and trimmed >= base_imp - 3.0:
        status, label = "GREEN", "GREEN · In Form"
    elif trimmed <= -2.0 or (trimmed < 0.0 and trimmed <= base_imp - 4.0):
        status, label = "RED", "RED · Cold / Watch"
    else:
        status, label = "YELLOW", "YELLOW · Neutral / Mixed"

    spike_note = f" · spike-filtered (raw {raw_mean:+.1f})" if spike_gap >= 2.5 else ""
    return {
        "status": status,
        "label": label,
        "recent_imp": round(trimmed, 2),
        "base_imp": round(base_imp, 2),
        "inns": min(n_inns, window),
        "note": f"Trimmed {trimmed:+.1f} vs career {base_imp:+.1f}/inns{spike_note}",
    }


def bowling_sequence_and_ace_audit(
    df: pd.DataFrame,
    team_variants: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build Pathivan-style Overs 1–20 × Matches bowling sequence grid + Unused-Ace-Overs captaincy audit."""
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()
    # Bowling innings of the team = matches where the team played, filtering to deliveries where batting_team != team
    t_matches = df.loc[df["batting_team"].isin(team_variants), "match_id"].unique()
    bowl_d = df[df["match_id"].isin(t_matches) & (~df["batting_team"].isin(team_variants))].copy()
    if bowl_d.empty:
        return pd.DataFrame(), pd.DataFrame()

    bowl_d["over_num"] = (bowl_d["balls_before"].fillna(0).astype(int) // 6) + 1
    bowl_d = bowl_d[bowl_d["over_num"].between(1, 20)]

    # Primary bowler per (match_id, innings, over_num)
    ov_b = (
        bowl_d.groupby(["match_id", "innings", "batting_team", "over_num"], observed=True)["bowler"]
        .agg(lambda s: s.dropna().mode().iloc[0] if not s.dropna().empty else "—")
        .reset_index()
    )
    match_order = (
        bowl_d.groupby(["match_id", "innings", "batting_team"], observed=True)
        .agg(max_over=("over_num", "max"))
        .reset_index()
    )
    match_order["Match"] = [f"M{i+1}: vs {bt}" for i, bt in enumerate(match_order["batting_team"])]
    ov_b = ov_b.merge(match_order[["match_id", "innings", "Match", "max_over"]], on=["match_id", "innings"], how="left")

    # Unused-Ace-Overs audit: identify team's top 3 frontline bowlers (by RAA saved/100, min 60 legal balls or top 3 by volume)
    nw = bowl_d[bowl_d["wide"] == 0]
    b_tot = (
        bowl_d.groupby("bowler", observed=True)
        .agg(legal=("legal", "sum"), conceded=("conceded", "sum"), wkts=("bowler_wkt", "sum"))
        .join(nw.groupby("bowler", observed=True)["b_raa"].sum().rename("raa"))
        .fillna(0)
    )
    b_tot = b_tot[b_tot["legal"] >= 24].copy()
    if not b_tot.empty:
        b_tot["raa_100"] = 100.0 * b_tot["raa"] / b_tot["legal"].clip(lower=1)
        aces = b_tot.sort_values(["raa_100", "legal"], ascending=[False, False]).head(3).index.tolist()
    else:
        aces = []

    audit_rows = []
    if aces:
        m_ov = (
            bowl_d.groupby(["match_id", "innings", "Match" if "Match" in bowl_d.columns else "batting_team", "bowler"], observed=True)
            .agg(legal=("legal", "sum"), runs=("conceded", "sum"), wkts=("bowler_wkt", "sum"))
            .reset_index()
        )
        m_ov = m_ov.merge(match_order[["match_id", "innings", "Match", "max_over"]], on=["match_id", "innings"], how="left")
        # Flag any match >= 18 overs where an ace played (bowled >= 1 over) yet finished with < 4 overs (<= 18 legal balls)
        ace_sub = m_ov[(m_ov["bowler"].isin(aces)) & (m_ov["max_over"] >= 18) & (m_ov["legal"] > 0) & (m_ov["legal"] <= 18)].copy()
        for _, r in ace_sub.iterrows():
            ov_bowled = round(r["legal"] / 6.0, 1)
            unused = round(4.0 - ov_bowled, 1)
            audit_rows.append({
                "Match": r["Match"],
                "Ace Bowler": r["bowler"],
                "Innings Length": f"{int(r['max_over'])} ov",
                "Overs Bowled": ov_bowled,
                "Unused Overs": unused,
                "Spell Figures": f"{int(r['wkts'])}/{int(r['runs'])}",
                "Flag": f"{unused:.1f} ace overs left unused in {int(r['max_over'])}-over innings",
            })

    return ov_b, pd.DataFrame(audit_rows)
