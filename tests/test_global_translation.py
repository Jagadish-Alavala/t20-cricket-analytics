"""Tests for the global model's signs, chronology and backtest denominators."""
import unittest
import pandas as pd
import numpy as np
from metrics import global_translation as m


class GaussianBridges(unittest.TestCase):
    def test_symmetric_contrast(self):
        h = pd.DataFrame(dict(player_key=["a","a","b","b","c"],league=["A","B","A","B","A"],
            age=[100]*5,usage=["Top order"]*5,balls=[200]*5,strike_rate_par=[140.]*5,
            strike_rate_mix=[0.]*5,strike_rate=[140.,160.,110.,130.,400.]))
        fit = m.bridges(h,"strike_rate")
        self.assertEqual(fit["players"],2)
        self.assertGreater(fit["mean"][0],fit["mean"][1])
        self.assertTrue((np.linalg.eigvalsh(fit["cov"])>0).all())
        h.loc[h.player_key=="a","strike_rate"] += 40
        np.testing.assert_allclose(m.bridges(h,"strike_rate")["mean"],fit["mean"],atol=1e-10)

    def test_economy_sign(self):
        h = pd.DataFrame(dict(economy=[6.7],economy_par=[8.5],economy_mix=[.2]))
        self.assertAlmostEqual(m.response(h,"economy")[0],2.)


@unittest.skipUnless((m.OUT/"summary.json").exists(),"Run Stage 7 locally")
class GlobalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f = pd.read_csv(m.OUT/"forecasts.csv",parse_dates=["finished","cutoff","last","training_end","calibration_end"])
        cls.p = pd.read_parquet(m.OUT/"panel.parquet")
        cls.s = pd.read_parquet(m.OUT/"scenarios.parquet")
        cls.l = pd.read_csv(m.OUT/"league_strength.csv")

    def test_split(self):
        f = self.f
        self.assertTrue((f.training_end<f.cutoff).all())
        self.assertTrue((f["last"]<f.cutoff).all())
        self.assertTrue((f.calibration_end.isna()|(f.calibration_end<f.cutoff)).all())
        self.assertTrue((f.finished>=f.cutoff).all())
        self.assertTrue((f.actual_balls>=60).all())
        self.assertFalse(f.duplicated(["target","destination","season","player_key"]).any())
        self.assertTrue(f.planned.eq(f.usage).all())

    def test_correct_editions(self):
        p = self.p
        b = p[p.league.eq("BBL")]
        self.assertTrue((b.end.dt.year==b.edition.astype(int)).all())
        self.assertTrue((b.start.dt.year==b.edition.astype(int)-1).all())
        self.assertEqual(p.query("league=='MLC' and edition=='2023'").matches.iloc[0],19)
        self.assertEqual(p.query("league=='GT20 Canada'").drop_duplicates(m.KEY).matches.sum(),44)

    def test_components(self):
        for d in [self.f,self.s]:
            self.assertTrue((d.source!=d.destination).all() and (d.source_balls>=60).all())
            a = d.par+d.context+d.role_effect+d.skill+d.league_shift+d.correction
            np.testing.assert_allclose(d.cal_forecast,a)
            self.assertTrue(d.cal_forecast.between(d.cal_low80,d.cal_high80).all())
            self.assertTrue((d.cal_low80>=0).all() and (d.skill_sd>0).all())

    def test_contrasts(self):
        l = self.l
        x = l.merge(l,left_on=["target","league","reference"],right_on=["target","reference","league"],validate="1:1")
        np.testing.assert_allclose(x.difficulty_x,-x.difficulty_y,atol=1e-8)
        np.testing.assert_allclose(x.low_x,-x.high_y,atol=1e-8)
        self.assertTrue(x.direct_x.eq(x.direct_y).all())
        self.assertTrue(l.loc[l.league.eq(l.reference),"difficulty"].eq(0).all())

    def test_rebuild_forecast_and_hide_future(self):
        f = self.f
        sample = f.query('target=="strike_rate" and destination=="T20 Blast" and season==2026 and player_key=="B:67300"')
        r = sample.iloc[0]
        perturbed = self.p.copy()
        perturbed.loc[perturbed.available>=r.cutoff,"strike_rate"] = 900
        h = m.eligible(perturbed,r.cutoff)
        q,_ = m.predict(h,r.destination,r.target)
        test = q[q.player_key==r.player_key].assign(cutoff=r.cutoff)
        archive = f.copy()
        archive.loc[archive.finished>=r.cutoff,"actual"] = -10000
        new = m.calibrate(test,archive).iloc[0]
        self.assertAlmostEqual(new.cal_forecast,r.cal_forecast)
        self.assertAlmostEqual(r.actual,23100/143)
        self.assertEqual(r.source_balls,360)
        self.assertEqual(r.prior_balls,0)
        self.assertNotEqual(r.planned,r.actual_usage)

    def test_scenarios(self):
        s = self.s
        self.assertFalse(s.duplicated(["target","destination","player_key","planned"]).any())
        self.assertTrue(s.groupby(["target","destination","player_key"]).planned.nunique().eq(3).all())
        self.assertTrue((s["last"]<s.cutoff).all())

    def test_test_report(self):
        v = pd.read_csv(m.OUT/"validation.csv")
        for r in v.query('season=="Pooled" and cohort=="All" and destination=="All"').itertuples():
            q = self.f[self.f.target.eq(r.target)]
            self.assertAlmostEqual((q.cal_forecast-q.actual).abs().mean(),r.cal_forecast_mae)
            self.assertAlmostEqual(q.actual.between(q.cal_low80,q.cal_high80).mean(),r.coverage)
            self.assertEqual(q.player_key.nunique(),r.players)
        self.assertEqual(m.pilot_comparison(self.f).iloc[0].n,91)  # 93 before split players were joined
