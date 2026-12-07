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


if __name__ == "__main__":
    unittest.main()
