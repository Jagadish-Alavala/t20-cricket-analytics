"""Smoke and data-integrity tests for T20_Analytics_App."""
import ast
import json
import sys
import unittest
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq

APP_DIR = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP_DIR))

import lib  # noqa: E402


class TestAppLogicAndData(unittest.TestCase):
    def test_all_views_parse_cleanly(self):
        views = list((APP_DIR / "views").glob("*.py")) + [APP_DIR / "streamlit_app.py", APP_DIR / "lib.py"]
        self.assertGreaterEqual(len(views), 10)
        for path in views:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    def test_phase_weights_sum_to_one(self):
        for over in range(0, 20):
            w = lib.phase_weights(over)
            self.assertAlmostEqual(sum(w.values()), 1.0, places=6)
            self.assertTrue(all(v >= 0 for v in w.values()))

    def test_recommend_returns_ranked_candidates(self):
        bats = lib.batters()[:5]
        bowls = [(b, 2) for b in list(lib.bowler_kind())[:2]]
        res = lib.recommend(bats, over_done=14, bowlers=bowls, need=0.8)
        self.assertEqual(len(res), len(bats))
        self.assertTrue(res["Score"].is_monotonic_decreasing)
        self.assertIn("Target", res.columns)

    def test_season_tables_and_summary_valid(self):
        sm = json.loads((APP_DIR / "data" / "summary.json").read_text())
        self.assertGreater(sm["matches"], 5000)
        self.assertGreater(sm["deliveries"], 1_000_000)
        bat = pd.read_csv(APP_DIR / "data" / "batting_seasons.csv")
        bowl = pd.read_csv(APP_DIR / "data" / "bowling_seasons.csv")
        self.assertGreater(len(bat), 1000)
        self.assertGreater(len(bowl), 1000)
        self.assertGreaterEqual(bat["league"].nunique(), 10)
        self.assertTrue({"league", "year", "player", "wpa", "raa"}.issubset(bat.columns))
        self.assertTrue({"league", "year", "player", "wpa", "raa"}.issubset(bowl.columns))

    def test_parquet_schema_supports_new_views(self):
        pq_path = APP_DIR / "data" / "balls.parquet"
        if not pq_path.exists():
            self.skipTest("balls.parquet not present locally")
        cols = set(pq.read_schema(pq_path).names)
        required = {
            "match_id", "innings", "year", "league", "venue", "batting_team",
            "batter", "bowler", "bat_hand", "kind", "style", "phase",
            "length", "line", "zone", "variation", "runs", "bat_runs",
            "conceded", "wide", "legal", "out", "bowler_wkt", "balls_before",
            "entry_ball", "raa", "waa", "impact", "wpa", "b_raa", "b_waa",
            "b_impact", "b_wpa",
        }
        self.assertTrue(required.issubset(cols), f"Missing columns: {required - cols}")

    def test_non_boundary_metrics(self):
        # 10 balls: 1 six, 1 four, 4 singles, 4 dots -> 14 runs; non-bnd = 8 balls, 4 runs -> NB SR 50.0
        self.assertAlmostEqual(float(lib.non_boundary_sr(14, 10, 1, 1)), 50.0, places=5)
        # 12 legal balls: 1 four, 1 six, 6 singles -> 16 runs; non-bnd = 10 balls, 6 runs -> NB Econ 3.60
        self.assertAlmostEqual(float(lib.non_boundary_econ(16, 12, 1, 1)), 3.6, places=5)

    def test_canonical_team_and_venue_aliases(self):
        s_t = pd.Series(["Royal Challengers Bangalore", "Kings XI Punjab", "Mumbai Indians", None])
        res_t = lib.norm_team_series(s_t)
        self.assertEqual(res_t.iloc[0], "Royal Challengers Bengaluru")
        self.assertEqual(res_t.iloc[1], "Punjab Kings")
        self.assertEqual(res_t.iloc[2], "Mumbai Indians")
        self.assertTrue(pd.isna(res_t.iloc[3]))

        s_v = pd.Series(["M Chinnaswamy Stadium, Bangalore", "Feroz Shah Kotla, Delhi", "Wankhede Stadium, Mumbai"])
        res_v = lib.norm_venue_series(s_v)
        self.assertEqual(res_v.iloc[0], "M.Chinnaswamy Stadium, Bengaluru")
        self.assertEqual(res_v.iloc[1], "Arun Jaitley Stadium, New Delhi")
        self.assertEqual(res_v.iloc[2], "Wankhede Stadium, Mumbai")

    def test_dynamic_field_html_generates_svg(self):
        sample = pd.DataFrame({
            "zone": ["Cover", "Mid wicket", "Fine leg", "Long on"],
            "bat_runs": [4, 6, 1, 4],
            "out": [0, 1, 0, 0],
            "dismissal": [None, "Caught", None, None],
            "kind": ["pace", "pace", "spin", "spin"],
            "length": ["Good", "Short", "Full", "Good"],
            "line": ["Outside off", "Stumps", "Leg", "Outside off"],
            "raa": [-0.3, 1.2, 0.1, 0.5],
        })
        html = lib.build_dynamic_field_html("Test Batter", sample, "Right")
        self.assertIn("<svg id=\"fld\"", html)
        self.assertIn("Test Batter", html)

    def test_pillar_csvs_present_and_non_empty(self):
        expected = {
            "p1": [
                "archetype_scarcity_2020_2027.csv",
                "big_stack_simulation.csv",
                "big_stack_simulation_draws.csv",
                "cheap_alternatives_2027.csv",
                "market_model_backtest.csv",
                "max_bid_ceilings_2027.csv",
                "valuation_2027.csv",
            ],
            "p2": [
                "bowling_rotation_case_studies.csv",
                "bowling_rotation_over_plan.csv",
                "entry_order_decisions_2026.csv",
                "home7_squad_fit_2026.csv",
                "venue_dew_profiles_2022_2026.csv",
                "venue_fresh_vs_used_splits.csv",
                "venue_start_time_splits.csv",
            ],
            "p3": [
                "match_audit_summary.csv",
                "plan_zone_table_ipl.csv",
                "spell_attribution_2026.csv",
                "turning_points_2026.csv",
            ],
            "p4": [
                "archive_coverage_audit.csv",
                "women_tier_phase_baselines.csv",
                "wpl_domestic_batting_watchlist_2026.csv",
                "wpl_domestic_bowling_watchlist_2026.csv",
            ],
        }
        for sub, files in expected.items():
            for fn in files:
                df = lib.pillar_csv(sub, fn)
                self.assertGreater(len(df), 0, f"Empty pillar CSV: {sub}/{fn}")

    def test_pillar_views_are_cloud_safe(self):
        pillar_views = [
            "auction_war_room.py",
            "tactical_milp.py",
            "post_match_review.py",
            "wpl_scouting.py",
            "dugout_sim.py",
            "stat_builder.py",
        ]
        for fn in pillar_views:
            src = (APP_DIR / "views" / fn).read_text(encoding="utf-8")
            self.assertNotIn("sqlite3", src, f"{fn} references sqlite3")
            self.assertNotIn("CRICKET_DB", src, f"{fn} references CRICKET_DB")
            self.assertNotIn("is_local", src, f"{fn} references is_local")

    def test_printable_brief_html_builder(self):
        df = pd.DataFrame({"Player": ["A"], "Surplus": [2.5]})
        html = lib.build_printable_brief_html(
            "Test Brief", "Subtitle", [("KPI", "10", "sub")], [("Section", "Note", df)]
        )
        self.assertIn("<!DOCTYPE html>", html)
        self.assertIn("Test Brief", html)
        self.assertIn("Player", html)

    def test_attack_defence_and_six_phase_profile(self):
        import matchup_profile as mp
        # 6-phase boundaries: balls_before 0 (ov 1), 24 (ov 5), 36 (ov 7), 54 (ov 10), 72 (ov 13), 96 (ov 17)
        s = mp.assign_six_phase(pd.Series([0, 24, 36, 54, 72, 96]))
        self.assertEqual(s.tolist(), mp.SIX_PHASE_ORDER)

        # Synthetic batter sample: strong vs SLA (away spin for RHB), weak vs Hard Lengths
        rows = []
        for i in range(25):
            rows.append({
                "match_id": f"m{i // 5}", "innings": 1, "batter": "Test RHB", "bat_hand": "Right",
                "wide": 0, "kind": "spin", "style": "SLA", "length": "Good", "variation": "Stock",
                "balls_before": 42 + (i % 12), "ball_no": i % 15 + 1, "entry_ball": 30,
                "bat_runs": 4 if i % 2 == 0 else 1, "out": 0, "raa": 0.40, "waa": 0.05,
            })
        for i in range(25):
            rows.append({
                "match_id": f"m{i // 5}", "innings": 1, "batter": "Test RHB", "bat_hand": "Right",
                "wide": 0, "kind": "pace", "style": "Pace", "length": "Back of length", "variation": "Stock",
                "balls_before": 96 + (i % 12), "ball_no": i % 15 + 1, "entry_ball": 30,
                "bat_runs": 0, "out": 1 if i % 5 == 0 else 0, "raa": -0.45, "waa": -0.06,
            })
        df = pd.DataFrame(rows)
        mat = mp.attack_defence_matrix(df, batter_hand="Right", min_balls=15)
        away = mat.loc[mat["Weapon"] == "Away-Turning Spin"].iloc[0]
        hard = mat.loc[mat["Weapon"] == "Hard Lengths (BoL/Short)"].iloc[0]
        self.assertGreaterEqual(away["Attack Score"], 1)
        self.assertGreaterEqual(away["Defence Score"], 1)
        self.assertLessEqual(hard["Attack Score"], -1)
        self.assertLessEqual(hard["Defence Score"], -1)

        ph6, meta = mp.six_phase_pacing(df, innings_mode="1st innings only")
        self.assertEqual(meta["balls_total"], 50)
        self.assertGreaterEqual(len(ph6), 2)
        swm = mp.squad_weapon_matrix(df, ["Test RHB"], min_balls=15)
        self.assertGreater(len(swm), 0)

        bat_meta = pd.DataFrame([{"Batter": "Test RHB", "Hand": "RHB", "Entry over": 13}])
        bowl_meta = pd.DataFrame([{"Bowler": "Test Bowler", "Style": "SLA", "PP%": 10.0, "Mid%": 80.0, "Death%": 10.0, "RAA saved/100": 8.0, "vs RHB RAA/100": 12.0, "vs LHB RAA/100": -4.0}])
        roles = mp.classify_batter_roles(swm, bat_meta)
        self.assertEqual(len(roles), 1)
        self.assertEqual(roles.iloc[0]["Matchup Archetype"], "Spin Destroyer")
        audit = mp.squad_structural_audit(bat_meta, bowl_meta, swm)
        self.assertGreaterEqual(len(audit), 5)
        traps = mp.bowler_vs_xi_traps(swm, bowl_meta, bat_meta)
        self.assertEqual(len(traps), 1)
        self.assertEqual(mp.pxib_tier(2.0), mp.PXIB_ORDER[0])
        self.assertEqual(mp.pxib_tier(18.0), mp.PXIB_ORDER[4])
        bat_meta["RAA/100"] = [10.0]
        bowl_meta["Balls"] = [120]
        ps, pwf = mp.additive_match_projection(180.0, 0.25, bat_meta, bowl_meta, audit)
        self.assertAlmostEqual(ps["wp_bat1_pct"] + ps["wp_chase_pct"], 100.0, places=1)
        self.assertEqual(len(pwf), 7)
        self.assertEqual(mp.death_hitting_gate(192.0, 34.0, 60), "True Death Finisher (SR≥180 & Avg≥25)")
        self.assertEqual(mp.death_hitting_gate(188.0, 13.0, 60), "Hollow High-SR Trap (Avg < 20)")
        self.assertEqual(mp.sfro_tier(0.95), mp.SFRO_ORDER[0])
        pct, lbl = mp.cap_risk_label(1.2, 120.0)
        self.assertAlmostEqual(pct, 1.0, places=1)
        self.assertIn("Zero structural risk", lbl)
        pos_sp = mp.positional_entry_split(df)
        self.assertGreater(len(pos_sp), 0)
        df["impact"] = 0.25
        sig = mp.contextual_form_signal(df, side="batter", window=5)
        self.assertEqual(sig["status"], "GREEN")


if __name__ == "__main__":
    unittest.main()
