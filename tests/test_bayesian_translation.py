"""Numerical identities, cutoff protections and same-player comparisons."""
import unittest
import numpy as np
import pandas as pd
from metrics import bayesian_translation as bt


class Equations(unittest.TestCase):
    def test_gaussian_posterior(self):
        x = np.ones((2,1))
        beta,cov,mult,df = bt.gaussian(x,np.array([4.,2.]),np.array([180.,180.]),1.)
        self.assertAlmostEqual(beta[0],2.)
        self.assertAlmostEqual(cov[0,0],1/3)
        self.assertEqual(df,10)
        self.assertAlmostEqual(mult,1.4)

    def test_poisson_offset(self):
        beta,cov,_,_ = bt.poisson(np.ones((2,1)),np.array([4,8]),np.log([4,8]))
        self.assertAlmostEqual(beta[0],0)
        self.assertAlmostEqual(cov[0,0],1/13)

    def test_roles(self):
        g = pd.DataFrame(dict(role=["batting"]*3+["bowling"]*3,pp_share=[.4,.2,.1,.5,.4,.2],
                              death_share=[.25,.23,.1,.3,.2,.1]))
        self.assertEqual(bt.classify(g).tolist(),["Top order","Finisher","Middle order","Death","Powerplay","Middle overs"])


@unittest.skipUnless((bt.OUT/"summary.json").exists(),"Run the local Stage 5 build")
class Forecasts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f = pd.read_csv(bt.OUT/"forecasts.csv")
        cls.data = pd.read_parquet(bt.OUT/"inputs.parquet")

    def test_cutoff(self):
        for target in bt.TARGETS:
            train,test = bt.split(self.data,2025,target)
            test = test.iloc[:3].copy()
            first = bt.project(train,test,target,intervals=True)
            test.loc[:,test.columns.str.startswith("actual_")] = np.nan
            second = bt.project(train,test,target,intervals=True)
            pd.testing.assert_frame_equal(first,second)
        self.assertTrue((self.f.training_end<self.f.cutoff).all())
        self.assertTrue(self.f[self.f.status=="projection"].observed.isna().all())

    def test_calibration_uses_earlier_errors_only(self):
        f = self.f.copy()
        f.loc[f.season>=2025,"observed"] = 999
        copy = bt.calibrate(f)
        for k in bt.LEVELS:
            sel = f.season<=2025
            np.testing.assert_allclose(copy.loc[sel,"factor"+str(k)],self.f.loc[sel,"factor"+str(k)])
            self.assertTrue(copy.loc[copy.season.eq(2022),"factor"+str(k)].eq(1.).all())

    def test_baseline_and_decomposition(self):
        rows = self.f
        stage4 = pd.read_csv(bt.SOURCE/"forecasts.csv").set_index(bt.KEY)
        self.assertEqual(len(rows),len(stage4))
        self.assertFalse(rows.duplicated(bt.KEY).any())
        stage4 = stage4.reindex(rows.set_index(bt.KEY).index)
        np.testing.assert_allclose(stage4.full,rows.stage4)
        np.testing.assert_allclose(stage4.observed,rows.observed,equal_nan=True)
        eta = rows[["offset","common","skills","role_term","player_term","log_adjustment"]].sum(axis=1)
        np.testing.assert_allclose(np.where(rows.target=="wickets_100",np.exp(eta),eta),rows.stage5)
        self.assertTrue((rows[rows.past_rows.eq(0)].player_term==0).all())

    def test_recompute_coverage(self):
        scores = pd.read_csv(bt.OUT/"coverage.csv")
        sample = self.f[self.f.status.eq("evaluated")]
        for row in scores.query('cohort=="all" and season=="pooled"').itertuples():
            marker = "" if row.method=="raw" else "adj_"
            x = sample[sample.target==row.target]
            low = x[marker+"low"+str(row.level)]
            high = x[marker+"high"+str(row.level)]
            self.assertEqual(len(x),row.n)
            self.assertAlmostEqual(x.observed.between(low,high).mean(),row.coverage)
            self.assertAlmostEqual((high-low).mean(),row.mean_width)
        for prefix in ("","adj_","skill_"):
            fields = [prefix+x for x in ["low95","low80","low50","high50","high80","high95"]]
            self.assertTrue((np.diff(self.f[fields].to_numpy(),axis=1)>=0).all())
