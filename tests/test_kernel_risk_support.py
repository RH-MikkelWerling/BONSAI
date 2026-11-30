import unittest
import numpy as np

from opera.visualization.kernel_risk_support import binned_ipcw_surface, support_coverage


class EffectiveSupportTests(unittest.TestCase):
    def test_coverage_distinguishes_squares_from_patients(self):
        effective = np.array([[30., 2.], [2., 2.]])
        mask = np.ones((2,2),bool)
        # One quarter of squares, but half the people meet ESS 25.
        result = support_coverage(effective,mask,mask,np.r_[np.zeros(10,int),np.ones(10,int)],
                                  np.zeros(20,int))
        self.assertEqual(result['ess_25_grid_fraction'], .25)
        self.assertEqual(result['ess_25_patient_fraction'], .5)
        self.assertEqual(result['ess_0_patient_fraction'], 1.)

    def test_small_coverage_counts_and_fractions_suppressed(self):
        mask = np.ones((2,2),bool)
        result = support_coverage(np.array([[30.,2.],[2.,2.]]),mask,mask,
                                  np.r_[np.zeros(2,int),np.ones(18,int)],np.zeros(20,int))
        self.assertTrue(np.isnan(result['ess_25_patients']))
        self.assertTrue(np.isnan(result['ess_25_patient_fraction']))

    def test_colocated_patients_are_not_collapsed_to_one(self):
        n = 100
        risk, support = binned_ipcw_surface(np.full(n, 8), np.full(n, 8),
            np.r_[np.ones(30), np.zeros(70)], np.ones(n), grid=17, sigma=2)
        self.assertAlmostEqual(risk[8,8], .3)
        self.assertAlmostEqual(support[8,8], 100)

    def test_large_weight_reduces_effective_support(self):
        weights = np.r_[100., np.ones(9)]
        _, support = binned_ipcw_surface(np.full(10, 8), np.full(10, 8),
            np.ones(10), weights, grid=17, sigma=2)
        self.assertAlmostEqual(support[8,8], weights.sum()**2 / (weights**2).sum())
        self.assertLess(support[8,8], 2)

    def test_uninformative_people_do_not_inflate_support(self):
        weights = np.r_[np.ones(4), np.zeros(196)]
        _, support = binned_ipcw_surface(np.full(200, 8), np.full(200, 8),
            np.ones(200), weights, grid=17, sigma=2)
        self.assertAlmostEqual(support[8,8], 4)

    def test_matches_individual_kernel_calculation_including_edges(self):
        ix, iy = np.array([0,4,4,8]), np.array([0,4,4,8])
        w, y = np.array([1.,3.,2.,1.]), np.array([1.,0.,1.,0.])
        sigma, radius = 1.3, int(4*1.3+.5)
        risk, support = binned_ipcw_surface(ix, iy, y, w, grid=9, sigma=sigma)
        k = np.exp(-.5*(np.arange(-radius,radius+1)/sigma)**2);k /= k.sum()
        for a,b in ((0,0),(4,4),(6,7)):
            dx,dy = a-ix,b-iy
            valid = (abs(dx)<=radius)&(abs(dy)<=radius)
            weights = w[valid]*k[dx[valid]+radius]*k[dy[valid]+radius]
            self.assertAlmostEqual(risk[a,b], (weights*y[valid]).sum()/weights.sum())
            self.assertAlmostEqual(support[a,b], weights.sum()**2/(weights**2).sum())

    def test_map_masks_sparse_observable_outcomes_consistently(self):
        import pandas as pd
        from opera.visualization.encoder_embedding_comparison import map_grids
        ids = [str(i) for i in range(200)]
        coords = pd.DataFrame(dict(patient_id=ids, model='model', x=0., y=0.,
                                   disease='disease', ipi_group='Low', predicted=.2))
        survival = pd.DataFrame(dict(patient_id=ids, time_days=np.r_[100.,100.,600.,600.,np.full(196,10.)],
                                     event=np.r_[1,1,0,0,np.zeros(196)]))
        old, _ = map_grids(coords,survival,grid=30,bandwidth=.1,frame=(-1,1,-1,1))
        new, meta = map_grids(coords,survival,grid=30,bandwidth=.1,frame=(-1,1,-1,1),risk_support='ipcw_ess',export_support=True)
        self.assertIn('mortality',set(old.layer))
        self.assertNotIn('mortality',set(new.layer))
        self.assertNotIn('predicted',set(new.layer))
        self.assertIn('support_band',set(new.layer))
        self.assertEqual(len(new[new.layer.eq('support_band')]), len(new[new.layer.eq('count')]))
        self.assertTrue(new.loc[new.layer.eq('support_band'), 'value'].eq(0).all())
        self.assertTrue(np.isnan(meta.informative_patients.iloc[0]))  # counts below five suppressed
        self.assertEqual(meta.risk_support_method.iloc[0], 'ipcw_kernel_kish_ess_v1')
        self.assertEqual(meta.supported_risk_grid_cells.iloc[0], 0)


if __name__ == '__main__':
    unittest.main()
