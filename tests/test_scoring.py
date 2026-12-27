"""Scorecard and model regressions. Run from the project root with unittest."""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

from metrics.scoring import EVENTS, score_deliveries
from metrics.t20_metrics import chase_probability, wicket_probabilities

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0,str(APP))
from lib import dismissal_events, non_boundary_econ


def delivery(code="0", runs=0, kind="", victim=None, text="", **extra):
    return dict(match_id="fixture", innings=1, seq=1, scoring=code, runs=runs,
                provider_kind=kind, batter_id=10, out_player_id=victim,
                commentary=text, is_wicket=int(victim is not None),
                nb_runs=np.nan, ca_wide=0, ca_nb=0, ca_bat=np.nan) | extra


class Scoring(unittest.TestCase):
    def test_no_ball_four(self):
        d = score_deliveries(pd.DataFrame([delivery("5ⁿᵇ",5)]))
        self.assertEqual((d.runs.sum(),d.bat_runs.sum(),d.conceded.sum(),d.legal.sum(),
                          (d.wide==0).sum(),d.bat_runs.isin([4,6]).sum()), (5,4,5,0,1,1))
        # Six dots plus that no-ball leave just the penalty in non-boundary economy.
        self.assertEqual(non_boundary_econ(5,6,0,0,4),1.0)

    def test_extras(self):
        d = score_deliveries(pd.DataFrame([
            delivery("2ⁿ⁺ᵇ",2), delivery("3ˡᵇ",3), delivery("5ʷᵈ",5),
            delivery("NoBall",6,match_id="CS:test",ca_bat=4,ca_nb=1,nb_runs=2)]))
        self.assertEqual(d.conceded.tolist(),[1,0,5,6])
        self.assertEqual(d.legal.tolist(),[0,1,0,0])
        self.assertEqual(d.bat_runs.tolist(),[0,0,0,4])

    def test_team_wickets_are_independent_of_bowler_credit(self):
        d = score_deliveries(pd.DataFrame([
            delivery(kind="retiredhurt",victim=20), delivery(kind="retiredout",victim=20),
            delivery(kind="runout",victim=20), delivery("1,W",1,"stumped",10,"Wide. Stumped."),
            delivery("1ⁿᵇ",1,"caught",10), delivery("1ⁿᵇ",1,"runout",20),
            delivery(kind="caught",victim=20), delivery(kind="timedout",victim=20)]))
        self.assertEqual(d.is_wicket.tolist(),[0,1,1,1,0,1,1,1])
        self.assertEqual(d.bowler_wkt.tolist(),[0,0,0,1,0,0,1,0])
        self.assertEqual(d.out_player_id.iloc[6],10)
        self.assertTrue(d.wide.iloc[3])
        self.assertTrue(pd.isna(d.out_player_id.iloc[0]))

    def test_review_must_match_original_delivery(self):
        e = pd.read_csv(EVENTS).iloc[:1].copy()
        r = e.iloc[0]
        d = pd.DataFrame([delivery(r.scoring,r.runs+1,victim=r.raw_out_id,match_id=r.match_id,
                                    seq=r.seq,innings=r.innings,batter_id=r.batter_id)])
        with self.assertRaisesRegex(ValueError,"Stale runs"):
            score_deliveries(d,e)

    def test_zero_ball_victim(self):
        d = pd.DataFrame(dict(match_id=["A","B"],team_wkt=[1,0],batter_key=["striker","other"],
                              out_key=["non-striker",None]))
        self.assertEqual(dismissal_events(d,d.match_id.eq("A")).victim.tolist(),["non-striker"])

    def test_end_of_chase(self):
        prob = chase_probability(0.64,np.array([2,2,2,2,1]),np.array([0,1,2,1,1]),
                                 np.array([1,0,0,1,0]),np.array([9,9,9,10,9]))
        np.testing.assert_allclose(prob,[1,.5,0,.5,.64])

    def test_logistic_wicket_credit(self):
        x = np.arange(400).reshape(100,4)
        team, credit = wicket_probabilities(x,np.arange(100)%2,np.arange(100)%4==1)
        self.assertTrue(((0<=credit)&(credit<=team)&(team<=1)).all())


@unittest.skipUnless((APP/"data/balls.parquet").exists(),"Local archive required")
class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = pd.read_parquet(APP/"data/balls.parquet",columns=[
            "match_id","innings","seq","runs","bat_runs","conceded","legal","wide","out",
            "team_wkt","bowler_wkt","event_kind","batter_key","out_key","bowler"])

    def test_rajapaksa_and_asif(self):
        d = self.d
        first = d[(d.match_id=="5d32dd93-2247-4a1c-90f8-bbd32794be29") & (d.innings==1)]
        self.assertEqual([first.runs.sum(),first.team_wkt.sum(),first.legal.sum(),
                          (first.wide==0).sum(),first.conceded.sum()],[197,4,120,121,196])
        r = first[first.seq==64].iloc[0]
        self.assertEqual((r.event_kind,r.out,r.team_wkt,r.bowler_wkt),("retired hurt",0,0,0))
        r = first[first.seq==117].iloc[0]
        self.assertEqual((r.runs,r.conceded,r.legal),(2,1,0))
        a = first[first.bowler=="KM Asif"]
        self.assertEqual((a.legal.sum(),a.conceded.sum(),a.bowler_wkt.sum()),(24,54,0))

    def test_reconstructed_ca_innings(self):
        d = self.d
        self.assertEqual(d[d.match_id=="CA:15581"].groupby("innings").runs.sum().tolist(),[187,114])

    def test_no_repeat_dismissal(self):
        d = self.d
        events = dismissal_events(d,d.team_wkt==1)
        events["innings"] = d.loc[events.index,"innings"]
        self.assertFalse(events.duplicated(["match_id","innings","victim"]).any())
        self.assertFalse(((d.event_kind=="retired hurt") & d.team_wkt.eq(1)).any())
        self.assertFalse((d.legal.eq(0)&d.wide.eq(0)&d.bowler_wkt.eq(1)).any())

    def test_season_denominator(self):
        d = pd.read_csv(APP/"data/bowling_seasons.csv")
        r = d[(d.league=="IPL")&(d.year==2024)&(d.player=="Jasprit Bumrah")].iloc[0]
        self.assertEqual((r.balls,r.legal_balls,r.runs,r.wkts,r.econ),(315,311,336,20,6.48))
