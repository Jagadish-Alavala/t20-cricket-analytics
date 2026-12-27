"""Regression, chronology, scoring and arithmetic checks for IPL translation."""
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from metrics import ipl_translation as tr


class Calculation(unittest.TestCase):
    def test_scorecard_denominators(self):
        # No-ball four, wide, dot and a wicket. Two legal balls and three faced.
        g = pd.DataFrame(dict(match_id=["m"]*4, innings=1, seq=range(4), league="SMAT",
            date=pd.Timestamp("2022-01-01"), batter_key="B:1", bowler_key="B:2", batter="A", bowler="B",
            runs=[5,1,0,0],bat_runs=[4,0,0,0],conceded=[5,1,0,0], legal=[0,0,1,1],
            bf=[1,0,1,1], pp=True, late=False, wd_runs=[0,1,0,0],credit=[0,0,0,1],
            boundary=[1,0,0,0],six=0,rotation=0,dot=[False,False,True,True]))
        a = tr.aggregate(g,"batting").iloc[0]
        b = tr.aggregate(g,"bowling").iloc[0]
        self.assertEqual((a.balls,a.runs,b.balls,b.runs,b.wickets),(3,4,2,6,1))
        self.assertAlmostEqual(a.strike_rate,400/3)
        self.assertAlmostEqual(b.economy,18)
        self.assertAlmostEqual(b.wickets_100,50)

    def test_training_only_standardization(self):
        x = pd.DataFrame(dict(signal=[-1,0,1],base_economy=[9]*3,actual_economy=[7,9,11]))
        pred, terms = tr.predict(x,x,"economy",["signal"])
        test = x.assign(actual_economy=-500)
        test.loc[2,"signal"] = 200000
        other,_ = tr.predict(x,test,"economy",["signal"])
        np.testing.assert_allclose(pred.iloc[:2],other.iloc[:2])
        np.testing.assert_allclose(pred,terms.sum(axis=1))


@unittest.skipUnless((tr.OUT/"summary.json").exists(),"build the Stage 4 outputs first")
class SavedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f = pd.read_csv(tr.OUT/"forecasts.csv")
        cls.panel = pd.read_parquet(tr.OUT/"panel.parquet")

    def test_inputs_before_cutoff(self):
        d = self.panel
        self.assertTrue((d.dom_last<d.cutoff).all())
        self.assertTrue((d.dom_last>=d.start).all())
        self.assertTrue((d.prior_last.isna()|(d.prior_last<d.cutoff)).all())
        self.assertTrue((d.actual_last.isna()|(d.actual_last>=d.cutoff)).all())
        self.assertTrue((self.f.last_training_date<self.f.cutoff).all())
        self.assertFalse(self.f.duplicated(["season","target","player_key"]).any())
        self.assertTrue(self.f.loc[self.f.status.eq("projection"),"observed"].isna().all())
        self.assertTrue(self.f.loc[self.f.status.eq("evaluated"),"actual_balls"].ge(60).all())

    def test_future_results_cannot_change_earlier_predictions(self):
        edited = self.panel.copy()
        edited.loc[edited.season>=2025,"actual_strike_rate"] = 999.
        new,_ = tr.forecast(edited)
        cols = ["season","player_key","target"]
        def prior_rows(f):
            return f[f.season.le(2025)].set_index(cols).sort_index().full
        np.testing.assert_allclose(prior_rows(new),prior_rows(self.f))

    def test_predictions_sum_and_errors(self):
        keys = ["player_key","season","role","target"]
        terms = pd.read_csv(tr.OUT/"contributions.csv").set_index(keys)
        expected = self.f.set_index(keys).full.reindex(terms.index)
        np.testing.assert_allclose(expected,terms.sum(axis=1).clip(lower=0))
        scores = pd.read_csv(tr.OUT/"validation.csv")
        for r in scores.query('minimum==60 and sample=="all"').itertuples():
            g = self.f[(self.f.target==r.target)&(self.f.status=="evaluated")]
            if r.season!="pooled":
                g = g[g.season==int(r.season)]
            self.assertEqual(len(g),r.n)
            self.assertAlmostEqual((g.full-g.observed).abs().mean(),r.full_mae)
        direct = pd.read_csv(tr.OUT/"component_forecasts.csv")
        for r in pd.read_csv(tr.OUT/"direct_skill.csv").itertuples():
            g = direct[(direct.role==r.role)&(direct.skill==r.skill)&(direct.actual_balls>=60)]
            self.assertEqual(len(g),r.n)
            self.assertAlmostEqual((g.translated-g.observed).abs().mean(),r.mae)

    def test_2025_fixtures_and_id_repairs(self):
        # Official IPL total excludes the suspended 8 May innings.
        g = self.panel[self.panel.season.eq(2025)]
        arya = g[(g.role=="batting")&(g.player_key=="B:75656")].iloc[0]
        self.assertEqual((arya.actual_runs,arya.actual_balls),(475,265))
        self.assertAlmostEqual(arya.actual_strike_rate,47500/265)
        data = pd.read_csv(tr.OUT/"identity_coverage.csv")
        ipl = data[(data.league=="IPL")&data.year.between(2019,2026)]
        self.assertTrue((ipl.events==ipl.identifiable_bowler).all())
        links = pd.read_csv(Path(tr.__file__).with_name("translation_bowlers.csv"))
        self.assertFalse(links.duplicated(["match_id","innings","seq"]).any())
        self.assertTrue((links[["share_id","share_key"]]>=.99).all().all())

    def test_match_records_reconcile_to_every_evaluated_case(self):
        m = pd.read_parquet(tr.OUT/"matches.parquet")
        cases = self.panel.query("season>=2022 and dom_balls>=60 and actual_balls>=60")
        keys = ["player_key","role"]
        s = cases[keys+["season","start","cutoff","dom_balls","dom_runs","actual_balls","actual_runs"]]
        d = s.merge(m,on=keys)
        for src,mask in [("dom",d.league.ne("IPL") & d.date.ge(d.start) & d.date.lt(d.cutoff)),
                         ("actual",d.league.eq("IPL") & d.date.dt.year.eq(d.season))]:
            by = keys+["season"]
            actual = d[mask].groupby(by)[["balls","runs"]].sum()
            expected = s.set_index(by)[[src+"_balls",src+"_runs"]]
            np.testing.assert_array_equal(expected.to_numpy(),actual.reindex(expected.index).to_numpy())
