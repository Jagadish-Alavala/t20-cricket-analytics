import unittest
import numpy as np
import pandas as pd
from metrics import replacements as m
from app.replacement_math import distances,rank


class OutcomeTests(unittest.TestCase):
    def test_good_bowler_costs_no_shortfall(self):
        x = pd.DataFrame(dict(rate=[9.,7.8],wk_rate=[4.,6.],pp_share=[.4,.4],death_share=[.2,.2],
                              four_six=[10.,10.],dot=[32.,32.],credit=[4.,4.]))
        a = m.performance(x)
        self.assertAlmostEqual(a["loss"][0,1],0.)
        self.assertAlmostEqual(a["loss"][1,0],.45)
        np.testing.assert_allclose(a["profile"],a["profile"].T)


@unittest.skipUnless((m.OUT/"summary.json").exists(),"Build local replacement files first")
class MatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = pd.read_parquet(m.OUT/"profiles.parquet")
        cls.v = pd.read_csv(m.OUT/"conditions.csv")
        cls.test = pd.read_csv(m.OUT/"cases.csv")
        cls.all = pd.read_csv(m.OUT/"frozen_shortlists.csv")
        cls.g = cls.p.query('season==2026 and destination=="IPL" and usage=="Top order"').reset_index(drop=True)
        cls.mix = cls.v.query('season==2026 and destination=="IPL"').iloc[0]

    def test_no_leakage(self):
        p = self.p
        self.assertTrue((p.training_end<p.cutoff).all())
        self.assertTrue((p["last"]<p.cutoff).all())
        self.assertTrue(p.balls.ge(120).all())
        self.assertTrue(p.source_balls.ge(60).all())
        self.assertTrue(p.family.ne("Unknown").all())
        self.assertFalse(p.duplicated(["season","role","destination","player_key"]).any())
        x = self.v.merge(p[["destination","season","cutoff"]].drop_duplicates(),on=["destination","season"],validate="m:1")
        self.assertTrue((pd.to_datetime(x.through)<x.cutoff).all())

    def test_no_self_and_unique(self):
        for row in self.all.itertuples():
            ids = row.top5.split("|")
            self.assertNotIn(row.player_key,ids)
            self.assertEqual(len(set(ids)),min(5,row.pool_n))
        for method in m.METHODS:
            self.assertFalse(self.test[method+"_key"].eq(self.test.player_key).any())

    def test_shortlist(self):
        alt = rank(self.g,"B:21033",self.mix)
        r = self.test.query('season==2026 and destination=="IPL" and player=="Travis Head" and role=="batting"').iloc[0]
        self.assertEqual(alt.head(5).player_key.tolist(),r.top5.split("|"))
        self.assertIn("Phil Salt",alt.head(2).player.tolist())
        np.testing.assert_allclose(alt.distance_replacement,.60*alt.distance_similar+
                                   .25*alt.distance_downside+.15*alt.distance_evidence_penalty)
        self.assertTrue(alt.distance_replacement.is_monotonic_increasing)

    def test_rank_invariance_and_direction(self):
        original = distances(self.g,self.mix)
        np.testing.assert_allclose(original["similar"],original["similar"].T)
        for method in m.METHODS:
            self.assertTrue(np.isinf(np.diag(original[method])).all())
            self.assertTrue(np.isfinite(np.min(original[method],axis=1)).all())
        q = self.g.assign(actual=np.arange(len(self.g)),actual_balls=9999)
        np.testing.assert_allclose(original["replacement"],distances(q,self.mix)["replacement"])

    def test_calendar_and_frozen_picks_survive_mutation(self):
        p = pd.read_parquet(m.OUT/"inputs.parquet")
        archive = pd.read_csv(m.gt.OUT/"forecasts.csv",parse_dates=["finished"])
        cutoff = self.g.cutoff.iloc[0]
        p.loc[p.available>=cutoff,["balls","runs","four_six_net","strike_rate"]] = 9999
        archive.loc[archive.finished>=cutoff,"actual"] = -2000
        projected = m.project(m.gt.eligible(p,cutoff),"IPL","batting",cutoff,archive)
        peers = projected[projected.usage.eq("Top order")]
        expected = rank(self.g,"B:21033",self.mix)
        new = rank(peers,"B:21033",self.mix)
        self.assertEqual(expected.player_key.tolist(),new.player_key.tolist())
        np.testing.assert_allclose(expected.distance_replacement,new.distance_replacement)

    def test_stage7_agreement(self):
        old = pd.read_csv(m.gt.OUT/"forecasts.csv")
        old = old[old.target.ne("wickets_100")]
        common = self.p.merge(old,on=["destination","season","player_key","role"],validate="1:1")
        self.assertGreater(len(common),1000)
        np.testing.assert_allclose(common.rate,common.cal_forecast,atol=1e-6)

    def test_coverage(self):
        self.assertEqual(self.all.qualified_peers.ge(3).sum(),len(self.test))
        self.assertTrue((self.all.recorded<=5).all())
        for r in pd.read_csv(m.OUT/"validation.csv").query('destination=="All" and usage=="All" and season=="Pooled"').itertuples():
            f = self.test[self.test.role.eq(r.role)]
            self.assertAlmostEqual((f.stage7_loss-f.replacement_loss).mean(),r.loss_gain)
            self.assertEqual(len(f),r.n)

    def test_venue_comparison(self):
        if not (m.OUT/"venue_cases.csv").is_file():
            self.skipTest("Run venue comparison")
        q = pd.read_csv(m.OUT/"venue_cases.csv")
        self.assertFalse(q.player_key.eq(q.ground_pick).any())
        np.testing.assert_allclose(q.loc[~q.changed,"ground_loss"],q.loc[~q.changed,"default_loss"])
        self.assertTrue(q.changed.any())
