"""Cheat sheets: ranks, bowling arms, plan lines, and that every card draws."""
import json, logging, runpy, sys, unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "app"), str(ROOT / "metrics")]
import cheat_sheets as cs  # noqa: E402

BOOK = json.loads(cs.OUT.read_text())


class TestCheatSheets(unittest.TestCase):
    def test_rank_direction(self):
        v = pd.Series({"a": 10.0, "b": 20.0, "c": 30.0, "d": 40.0})
        up, down = cs.rank_table(v, 1), cs.rank_table(v, -1)
        self.assertEqual((up.loc["d", "rank"], up.loc["d", "high"]), (1, True))
        self.assertEqual((up.loc["a", "rank"], up.loc["a", "high"]), (1, False))      # worst, counted from the bottom
        self.assertEqual((down.loc["a", "rank"], down.loc["a", "high"]), (1, True))   # low is good: lowest is best

    def test_bowling_arm(self):
        self.assertEqual([cs.arm_of(s) for s in ("LFM", "RF", "RM/OB", "LMF", "SLA", "LBG", "LWS", "-")],
                         ["Left", "Right", "Right", "Left", None, None, None, None])
        arm = pd.read_csv(cs.ARMS).set_index("bowler").arm
        self.assertEqual([arm[n] for n in ("Trent Boult", "Arshdeep Singh", "Thangarasu Natarajan")], ["Left"] * 3)
        self.assertEqual([arm[n] for n in ("Jasprit Bumrah", "Mohammad Shami", "Matheesha Pathirana")], ["Right"] * 3)

    def test_plan_needs_evidence(self):
        t = lambda k, balls, edge: {"type": k, "balls": balls, "edge": edge, "sr": 100}
        self.assertIn("No bowling type", cs.batter_plan([t("Leg-spin", 300, -2), t("Off-spin", 300, 2)], 140, 1)["do"])
        self.assertIn("No bowling type", cs.batter_plan([t("Leg-spin", 40, -20)], 140, 1)["do"])  # too few balls
        p = cs.batter_plan([t("Leg-spin", 300, -10), t("Off-spin", 300, 9)], 140, .5)
        self.assertTrue(p["do"].startswith("Bowl leg-spin") and p["avoid"].startswith("Hold back off-spin"))
        self.assertIn("about 5 runs", p["note"])

    def test_bowler_plan(self):
        easy, hard, usual = (cs.bowler_plan(v, "Leg-spin", 2) for v in (9, -9, 2))
        self.assertTrue(easy["do"].startswith("Attack") and hard["do"].startswith("See these overs off") and usual["do"].startswith("Play"))
        self.assertIsNone(easy["avoid"])
        self.assertIn("Send in left-handers", cs.bowler_plan(0, "Left-arm orthodox", 18)["avoid"])
        self.assertIn("Send in right-handers", cs.bowler_plan(0, "Off-spin", -9)["avoid"])

    def test_one_person_one_name(self):
        both = BOOK["batters"].keys() & BOOK["bowlers"].keys()
        self.assertGreater(len(both), 20)
        for n in both:
            self.assertEqual(BOOK["batters"][n]["id"], BOOK["bowlers"][n]["id"], n)
        self.assertGreater(BOOK["bowlers"]["Rashid Khan"]["balls"], 4000)            # 3,113 before his franchise id was joined

    def test_batting_hands(self):
        for n, hand in {"Joe Clarke": "right", "Sam Hain": "right", "Alex Lees": "left", "Adam Lyth": "left", "Travis Head": "left", "Virat Kohli": "right"}.items():
            self.assertIn(f"{hand}-handed", BOOK["batters"][n]["sub"], n)

    def test_county_grounds_stay_apart(self):
        self.assertTrue({"County Ground, Hove", "County Ground, Bristol", "County Ground, Taunton"} <= set(BOOK["grounds"]))
        self.assertFalse({"County Ground", "The County Ground"} & set(BOOK["grounds"]))

    def test_agrees_with_season_tables(self):
        def totals(file, cols, name):
            s = pd.read_csv(ROOT / "app" / "data" / file)
            s = s[(s.year >= 2022) & s.league.isin(cs.LEAGUES)]
            return s.assign(player=s.player.str.replace(r"\s*\[.*\]", "", regex=True))[lambda x: x.player == name][cols].sum()
        for name in ("Travis Head", "Suryakumar Yadav", "Jos Buttler", "Virat Kohli"):
            c, s = BOOK["batters"][name], totals("batting_seasons.csv", ["runs", "balls"], name)
            self.assertEqual(c["balls"], s.balls)
            self.assertAlmostEqual(c["stats"]["sr"][0], 100 * s.runs / s.balls, places=2)
        for name in ("Jasprit Bumrah", "Adil Rashid", "Shaheen Shah Afridi"):
            c, s = BOOK["bowlers"][name], totals("bowling_seasons.csv", ["runs", "legal_balls", "wkts"], name)
            self.assertEqual((c["balls"], c["wkts"]), (s.legal_balls, s.wkts), name)
            self.assertAlmostEqual(c["econ"], 6 * s.runs / s.legal_balls, places=2)

    def test_headlines_and_cards(self):
        logging.disable(logging.WARNING)
        page = runpy.run_path(str(ROOT / "app" / "views" / "cheat_sheets.py"))
        m = BOOK["meta"]
        self.assertFalse(m["ground_stats"]["chase"]["repeats"])
        for name, c in BOOK["batters"].items():
            html = page["batter_card"](name, c, m["batter_stats"])
            self.assertEqual(html.count("<section"), html.count("</section>"))
            self.assertNotRegex(html, r"\b(?:nan|None|inf)\b")
            self.assertLessEqual(sum(c["hist"]), c["innings"])
        self.assertFalse(m["bowler_stats"]["bpw"]["repeats"])
        for name, c in BOOK["bowlers"].items():
            html = page["bowler_card"](name, c, m["bowler_stats"])
            self.assertEqual(html.count("<section"), html.count("</section>"))
            self.assertNotRegex(html, r"\b(?:nan|None|inf)\b")
            self.assertLessEqual(sum(c["hist"]), c["games"])
        for name, c in BOOK["grounds"].items():
            page["ground_card"](name, c, m["ground_stats"])
            self.assertEqual(sum(c["hist"]), c["games"])


if __name__ == "__main__":
    unittest.main()
