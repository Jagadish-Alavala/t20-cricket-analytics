"""Chronology, conditional rates and unconditional workload checks."""
import unittest
import numpy as np
import pandas as pd
from metrics import newcomer_translation as m


class Equations(unittest.TestCase):
    def test_constant_effect(self):
        np.testing.assert_allclose(m.paired([2.,2.,2.],["a","a","b"]),[2.,2.])

    def test_equal_profiles(self):
        w = m.weights(np.ones(8))
        np.testing.assert_allclose(w,.125)
        self.assertAlmostEqual(1/(w@w),8)


@unittest.skipUnless((m.OUT/"summary.json").exists(),"Build Stage 6 locally")
class NewcomerForecasts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.ref = m.load_inputs()
        cls.f = pd.read_csv(m.OUT/"forecasts.csv")
        cls.op = pd.read_csv(m.OUT/"opportunities.csv")
        cls.peers = pd.read_parquet(m.OUT/"peers.parquet")

    def test_same_stage5_population(self):
        prev = self.ref.set_index(m.bt.KEY).sort_index()
        curr = self.f.set_index(m.bt.KEY).sort_index()
        pd.testing.assert_index_equal(prev.index,curr.index)
        np.testing.assert_allclose(prev.stage5,curr.stage5)
        np.testing.assert_allclose(prev.observed,curr.observed,equal_nan=True)
        self.assertTrue((curr.status.eq("evaluated")==curr.actual_balls.ge(60)).all())

    def test_chronology(self):
        d = self.data
        self.assertTrue((d.bid_date.isna()|(d.bid_date<d.deadline)).all())
        self.assertTrue((d.bid_year.isna()|(d.season-d.bid_year).between(0,2)).all())
        self.assertTrue((d.dom_last<d.cutoff).all())
        p = self.peers
        self.assertTrue((p.peer_season<p.season).all())
        self.assertFalse((p.peer_key==p.player_key).any())
        self.assertTrue((p.peer_ipl_balls>=60).all())
        self.assertTrue((p.groupby(m.bt.KEY).peer_key.nunique()==m.K).all())
        np.testing.assert_allclose(p.groupby(m.bt.KEY).weight.sum(),1.)

    def test_future_outcomes_do_not_change_inputs(self):
        d = self.data
        q = d.query('season==2025 and player_key=="B:75656" and role=="batting"')
        self.assertEqual(len(q),1)
        history = d[d.season<2025]
        past = history.query('role=="batting" and actual_balls>=60').reset_index(drop=True)
        changed = q.assign(actual_balls=1,actual_strike_rate=600,actual_runs=6)
        pd.testing.assert_frame_equal(m.opportunity(history,q)[0],m.opportunity(history,changed)[0])
        pd.testing.assert_frame_equal(m.neighbours(past,q),m.neighbours(past,changed))
        with self.assertRaises(ValueError):
            m.neighbours(pd.concat([past,q]),q)
        with self.assertRaises(ValueError):
            m.opportunity(pd.concat([history,q]),q)

    def test_blend(self):
        f = self.f.set_index(m.bt.KEY).sort_index()
        p = self.peers
        shift = ((p.outcome-p.season_mean-p.role_delta)*p.weight).groupby([p[k] for k in m.bt.KEY]).sum().sort_index()
        np.testing.assert_allclose(shift,f.peer_shift,atol=1e-10)
        self.assertTrue(f.peer_weight.between(0,.50000001).all())
        np.testing.assert_allclose(f.stage6,np.maximum(0,f.stage5+f.peer_weight*(f.role_base+shift-f.stage5)))

    def test_missingness(self):
        f = self.f
        self.assertTrue(f.loc[~f.bcci_key,["p_any","expected_balls","stage6_total","observed_total","actual_balls"]].isna().all().all())
        self.assertTrue(f.loc[f.status.eq("projection"),["observed","actual_balls","observed_total"]].isna().all().all())
        self.assertTrue(f.stage6.notna().all())
        watch = pd.read_csv(m.OUT/"watchlist_2027.csv")
        self.assertFalse(watch.duplicated(m.IDENTITY).any())
        self.assertEqual(len(watch),len(self.op.query('season==2027 and market=="Current purchase"')))

    def test_workload(self):
        d = self.f[self.f.bcci_key]
        self.assertTrue((d.new_low80<=d.new_high80).all())
        np.testing.assert_allclose(1-d.p_any+d.p_short+d.p_regular,1.)
        self.assertTrue(d[["p_any","p_short","p_regular"]].apply(lambda x:x.between(0,1)).all().all())
        self.assertTrue(d.short_balls.between(1,59).all() and d.regular_balls.ge(60).all())
        np.testing.assert_allclose(d.expected_balls,d.p_short*d.short_balls+d.p_regular*d.regular_balls)
        np.testing.assert_allclose(d.stage6_total,(d.p_short*d.short_balls*d.short_rate+
                                  d.p_regular*d.regular_balls*d.stage6)/d.target.map(m.UNITS))
        scored = d[d.actual_balls.notna()]
        self.assertTrue(scored.loc[scored.actual_balls.gt(0),"observed"].notna().all())
        np.testing.assert_allclose(scored.observed_total,np.rint(scored.observed_total),atol=1e-8)

    def test_brier(self):
        v = pd.read_csv(m.OUT/"opportunity_validation.csv")
        for r in v.query('season=="Pooled" and market=="All"').itertuples():
            q = self.op[self.op.role.eq(r.role)&self.op.bcci_key&self.op.actual_balls.notna()]
            self.assertEqual(len(q),r.n)
            self.assertAlmostEqual(((q.p_regular-q.actual_balls.ge(60))**2).mean(),r.p_regular)
