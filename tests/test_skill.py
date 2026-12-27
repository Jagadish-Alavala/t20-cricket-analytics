"""Timing, shrinkage, scoring and real-match checks for Stage 3."""
import json
import os
import sqlite3
from contextlib import closing
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from metrics import player_skill as ps, reviewed_limits as limits

DB = Path(os.environ.get("CRICKET_DB", ps.ROOT.parent / "bcci_commentary/cricket.db"))
OUT = ps.DEFAULT_OUT


class Design(unittest.TestCase):
    def test_no_same_day_or_future_scoring(self):
        d = pd.DataFrame(dict(day=[1,1,1,2,2,3], league=list("AABABB"), runs=[1,0,2,4,1,0]))
        before = ps.lagged_rates(d, "runs", 1.2)
        np.testing.assert_allclose(before[:3], 1.2)
        d.loc[d.day>=2,"runs"] = 6
        after = ps.lagged_rates(d, "runs", 1.2)
        np.testing.assert_allclose(after[:5], before[:5])
        self.assertGreater(after[5], before[5])

    def test_order_includes_unfaced_run_out(self):
        d = pd.DataFrame(dict(match_id=["m"]*4, innings=[1,1,1,2], seq=[1,2,3,1],
                         batter_key=list("AACA"), team_wkt=[1,0,0,0], out_key=["B",None,None,None]))
        self.assertEqual(list(ps.positions(d)), [1,1,3,1])

    def test_holdout_and_unseen(self):
        codes = {"striker":np.array([1,1,2,2,3,0])}
        for logistic in [False,True]:
            y = np.array([1.,1.,0.,0.,0.,1.])
            weights, offset = np.ones(4), np.zeros(6)
            model = ps.fit(codes,y,weights,offset,{"striker":2},logistic)
            y[4:] = 1-y[4:]
            other = ps.fit(codes,y,weights,offset,{"striker":2},logistic)
            eff = model[1]["striker"]
            np.testing.assert_allclose(eff, other[1]["striker"])
            self.assertAlmostEqual(eff[1]+eff[2],0)
            self.assertGreater(eff[1],0)
            self.assertEqual(eff[3],0)
            self.assertEqual(eff[0],0)
            if not logistic:
                self.assertAlmostEqual(eff[1],.25)

    def test_stale_review_fails_closed(self):
        d = pd.DataFrame(dict(match_id=[limits.WIDE_MATCH],innings=[2],seq=[63],
                              wide=[False],runs=[0],batter_id=[999]))
        with self.assertRaises(ValueError):
            limits.correct_wide(d)


@unittest.skipUnless(DB.is_file(),"local T20 database required")
class ReviewedInnings(unittest.TestCase):
    def test_reviewed_innings(self):
        with closing(sqlite3.connect(DB.resolve().as_uri()+"?mode=ro",uri=True)) as con:
            wide = con.execute("""SELECT runs,bat_runs,conceded,wide,legal,wp_valid
                FROM t20_events WHERE match_id=? AND innings=2 AND seq=63""",(limits.WIDE_MATCH,)).fetchone()
            self.assertEqual(wide,(1,0,1,1,0,1))
            for match,(_,target,n,total,_) in limits.CHASES.items():
                x = con.execute("""SELECT min(target),max(target),count(*),sum(runs),min(wp_valid)
                    FROM t20_events WHERE match_id=? AND innings=2""",(match,)).fetchone()
                self.assertEqual(x,(target,target,n,total,1))
            for match,inn,seq,_,_ in limits.MISCOUNTS:
                x = con.execute("""SELECT seq,balls_before+balls_left,wp_valid FROM t20_events
                    WHERE match_id=? AND innings=? AND seq BETWEEN ? AND ? ORDER BY seq""",
                    (match,inn,seq-1,seq)).fetchall()
                self.assertEqual(x,[(seq-1,120,1),(seq,121,1)])

    def test_retired_hurt_still_excluded(self):
        with closing(sqlite3.connect(DB.resolve().as_uri()+"?mode=ro",uri=True)) as con:
            x = con.execute("""SELECT is_wicket,bowler_wkt,wkt_impact,wkt_wpa FROM t20_events
                WHERE match_id='5d32dd93-2247-4a1c-90f8-bbd32794be29' AND innings=1 AND seq=64""").fetchone()
            self.assertEqual(x,(0,0,0,0))


@unittest.skipUnless((OUT/"predictions.parquet").is_file(),"build local Stage 3 forecasts first")
class Forecasts(unittest.TestCase):
    def test_rebuild_predictions(self):
        d = pd.read_parquet(OUT/"predictions.parquet")
        summary = json.loads((OUT/"model_summary.json").read_text())
        self.assertEqual(len(d),summary["test_events"])
        self.assertFalse(d.duplicated(["match_id","innings","seq"]).any())
        self.assertTrue((d.balls_before<120).all())
        self.assertTrue((d.loc[d.innings.eq(2),"need"]>0).all())
        parts = d.filter(regex="^effect_")
        self.assertTrue(np.isfinite(parts).all().all())
        np.testing.assert_allclose((d.era_base+parts.sum(axis=1)).clip(lower=0),d.runs_prediction)
        for model in ["prediction","context","without_opponent","no_era"]:
            # A batter-only run forecast cannot bound a bowler-only charge forecast.
            floor = "runs_bowler_only" if model=="without_opponent" else "runs_"+model
            self.assertTrue((d["charge_"+model]>=d[floor]).all())
            self.assertTrue(d["wicket_"+model].between(0,1).all())
        v = pd.read_csv(OUT/"validation.csv")
        for row in v[v.model.eq("joint")].itertuples():
            f = d[d.date.dt.year.eq(row.year)]
            err = f[ps.TARGETS[row.target]]-f[row.target+"_prediction"]
            self.assertEqual(len(f),row.events)
            self.assertAlmostEqual(err.mean()*100,row.bias_100)
            self.assertAlmostEqual((err**2).mean(),row.mse)
        ratings = pd.read_csv(OUT/"ratings.csv")
        self.assertTrue((pd.to_datetime(ratings.last_date).dt.year<ratings.as_of).all())
        self.assertFalse(ratings.duplicated(["role","as_of","player_key"]).any())

    def test_stage_two_comparator(self):
        original = OUT.parent/"stage2_metrics/player_validation.csv"
        if not original.exists():
            self.skipTest("Requires prior validation")
        comp = pd.read_csv(original).merge(pd.read_csv(OUT/"impact_validation.csv"),on=["role","year","players"])
        self.assertEqual(len(comp),4)
        for name in ("raw","adjusted"):
            np.testing.assert_allclose(comp[name],comp["prior_"+name+"_spearman"],atol=1e-6)
