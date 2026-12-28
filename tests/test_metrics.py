"""Resource, attribution and real-match checks for the Stage 2 model."""
import json
import os
from pathlib import Path
import sqlite3
import unittest
import numpy as np
import pandas as pd
from app.metric_math import remaining, probability
from metrics import t20_metrics, t20_report

ROOT = Path(__file__).resolve().parents[1]
DB = Path(os.environ.get("CRICKET_DB",ROOT.parent/"bcci_commentary/cricket.db"))
PARAMS = json.loads((ROOT/"app/data/summary.json").read_text())["parameters"]
P = [PARAMS[f"p{i}"] for i in range(9)]


class Resources(unittest.TestCase):
    def test_wickets_and_balls(self):
        for scale in (0.75, 0.90, 1, 1.08, 1.2, 1.4):
            grid = remaining(P,np.arange(121)[:,None],np.arange(11),scale)
            self.assertTrue((np.diff(grid,axis=0)>=-1e-10).all())
            self.assertTrue((np.diff(grid,axis=1)<=1e-10).all())
            np.testing.assert_array_equal(grid[0],0)
            np.testing.assert_array_equal(grid[:,10],0)
        # Below-average par scales proportionally (DL Standard) so R(120, 0, par/R_std) == par
        self.assertAlmostEqual(float(remaining(P, 120, 0, 0.85)), 0.85 * float(remaining(P, 120, 0, 1.0)), places=6)

    def test_chase_boundaries(self):
        for score,expected in [(178,1),(177,1),(176,.5),(175,0)]:
            self.assertEqual(probability(6,2,score,0,166,177,0,5),expected)
        self.assertEqual(probability(6,2,176,0,166,177,9,10),.5)
        self.assertEqual(probability(6,1,0,166,166,177,120,0),.5)


class Identity(unittest.TestCase):
    def test_link_ids(self):
        same = t20_metrics.SAME_ID
        self.assertFalse(set(same) & set(same.values()))  # no chains: every id maps straight to the main one
        d = pd.DataFrame({"match_id":["m1","m2"],"batter_key":["CA:46","B:28502"],"bowler_key":["B:1","B:1"],"out_key":[None,"B:28502"]})
        apart = pd.concat([d,pd.DataFrame({"match_id":["m1"],"batter_key":["B:28502"],"bowler_key":["B:1"],"out_key":[None]})])
        t20_metrics.link_ids(d)
        self.assertEqual(d.batter_key.tolist(),["B:28502"]*2)
        t20_metrics.link_ids(apart)  # both in m1: two people
        self.assertEqual(apart.batter_key.tolist(),["CA:46","B:28502","B:28502"])

    @unittest.skipUnless((ROOT/"app/data/balls.parquet").exists(),"Local archive required")
    def test_archive_players(self):
        d = pd.read_parquet(ROOT/"app/data/balls.parquet",columns=["match_id","innings","year","league","runs","team_wkt","legal","batter_key","batter","bat_hand","bowler_key"])
        hand = d.dropna(subset=["bat_hand"]).drop_duplicates("batter").set_index("batter").bat_hand
        self.assertEqual([hand[n] for n in ("Joe Clarke","Sam Hain","Alex Lees","Adam Lyth","Phil Salt")],["Right","Right","Left","Left","Right"])
        self.assertFalse((set(d.batter_key.dropna())|set(d.bowler_key.dropna())) & set(t20_metrics.SAME_ID))
        # one match counted from both feeds: same league, year and first innings, with shared batters and bowlers
        g = d[d.innings.eq(1)].groupby("match_id",observed=True)
        bat, bowl = g.batter_key.agg(set), g.bowler_key.agg(set)
        first = g[["runs","team_wkt","legal"]].sum()
        ids = first.join(g[["league","year"]].first().astype({"league":str})).groupby(["league","year","runs","team_wkt","legal"]).groups
        twice = [(x,y) for ms in ids.values() for i,x in enumerate(ms) for y in ms[i+1:]
                 if x.startswith("CA:") != y.startswith("CA:") and min(len(bat[x]&bat[y]),len(bowl[x]&bowl[y])) >= 2]
        self.assertEqual(twice,[])


@unittest.skipUnless(DB.exists(),"Local database required")
class ArchiveMetrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = sqlite3.connect(DB.resolve().as_uri()+"?mode=ro",uri=True)
        cls.db.row_factory = sqlite3.Row

    @classmethod
    def tearDownClass(cls):
        cls.db.close()

    def event(self,mid,inn,seq):
        r = self.db.execute("SELECT * FROM t20_events WHERE match_id=? AND innings=? AND seq=?",
                            (mid,inn,seq)).fetchone()
        self.assertIsNotNone(r)
        return r

    def test_bumrah_wicket(self):
        r = self.event('0aaa903c-1b4e-4647-b739-bdfa695798f4',2,109)
        self.assertEqual((r["bowler"],r["score_before"],r["balls_left"],r["bowler_wkt"]),
                         ("Jasprit Bumrah",156,15,1))
        safe = float(remaining(P,14,5,r["lam"]))
        lost = float(remaining(P,14,6,r["lam"]))
        self.assertAlmostEqual(r["wicket_value"],safe-lost)
        self.assertAlmostEqual(r["impact"],lost-r["remaining_before"])
        self.assertAlmostEqual(r["raa"],-r["exp_bat"])
        self.assertAlmostEqual(r["waa"],r["exp_wkts"]-1)
        self.assertAlmostEqual(r["bowler_wpa"],r["wp_before"]-r["wp_after"])

    def test_engine_and_simulator_agree_on_late_chases(self):
        finish = (PARAMS["close_intercept"],PARAMS["close_slope"])
        for mid,seq in [("0aaa903c-1b4e-4647-b739-bdfa695798f4",109),
                        ("a955a189-b359-4fcd-972f-04ceb7af3a11",123)]:
            r = self.event(mid,2,seq)
            b,w=r["balls_left"],r["wkts_before"]
            full=remaining(P,120,0,r["lam"])
            wp=probability(PARAMS["exponent"],2,r["score_before"],remaining(P,b,w,r["lam"]),
                           full,r["target"],b,w,finish)
            self.assertAlmostEqual(wp,r["wp_before"])

    def test_conflicting_target_suppression(self):
        invalid=self.db.execute("select count(*) from t20_events where wp_valid=0 and (wpa is not null or wp_before is not null or wp_after is not null)").fetchone()[0]
        self.assertEqual(invalid,0)

    def test_non_striker(self):
        r = self.event("CS:419141",2,125)
        self.assertNotEqual(r["batter_key"],r["out_key"])
        self.assertEqual(r["bowler_wkt"],0)
        self.assertAlmostEqual(r["wkt_impact"],-r["wicket_value"])
        self.assertAlmostEqual(r["bowler_wpa"],-(r["wpa"]-r["wkt_wpa"]))

    def test_rinku_sequence(self):
        events = [self.event("a955a189-b359-4fcd-972f-04ceb7af3a11",2,i) for i in range(119,124)]
        self.assertEqual(sum(r["runs"] for r in events),30)
        self.assertAlmostEqual(sum(r["impact"] for r in events),30-events[0]["remaining_before"])
        self.assertAlmostEqual(sum(r["wpa"] for r in events),1-events[0]["wp_before"])
        self.assertEqual(events[-1]["wicket_value"],0)

    def test_winning_wide(self):
        r=self.event("367717e0-6c93-4a47-af1b-a4f5aa29aa1b",2,117)
        self.assertEqual((r["wide"],r["legal"],r["wp_after"]),(1,0,1))
        self.assertIsNone(r["exp_bat"])
        self.assertAlmostEqual(r["impact"],5)

    def test_reports_against_sql(self):
        d=pd.read_sql("select * from t20_events where league='IPL' and year=2024 order by match_id,innings,seq",self.db)
        for side,fn,key in [('batting',t20_report.batting,'batter_key'),('bowling',t20_report.bowling,'bowler_key')]:
            report=fn(d)
            sql=pd.read_sql(f"select * from t20_{side} where league='IPL' and year=2024",self.db).set_index(key)
            for metric in ["RAA","WAA","IMPACT","WPA","ADJ IMP/100"]:
                name="adj_impact_rate" if metric=="ADJ IMP/100" else metric.lower()
                np.testing.assert_allclose(report[metric],sql.loc[report.index,name],atol=.00501,equal_nan=True)
            if side=="bowling":
                r=report.loc["B:16096"]
                self.assertEqual((r.RUNS,r.LEGAL,r.WKTS),(336,311,20))
                self.assertEqual(round(r.ECON,2),6.48)
