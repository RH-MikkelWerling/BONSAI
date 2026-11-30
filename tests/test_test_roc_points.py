import unittest
import numpy as np
from opera.evaluation.test_roc_points import sensitivities


class TestRocTests(unittest.TestCase):
    def test_perfect_ranking(self):
        result=sensitivities([.9,.8,.2,.1],[1,1,0,0],np.ones(4))
        np.testing.assert_allclose(result,1.)

    def test_all_ties_are_interpolated_without_order_bias(self):
        for labels in ([1,1,0,0],[0,1,0,1]):
            result=sensitivities([.5]*4,labels,np.ones(4))
            np.testing.assert_allclose(result,[[.2,.1,.05]])

    def test_bootstrap_reestimates_boundary(self):
        p=[.9,.8,.7,.1];y=[1,0,1,0]
        w=np.array([[1,1,1,1],[1,0,1,2]])
        values=sensitivities(p,y,w,[.9])[:,0]
        self.assertAlmostEqual(values[0],.5)
        self.assertAlmostEqual(values[1],1.)

    def test_weighted_controls_and_invalid_draw(self):
        p=[.9,.8,.8,.1];y=[1,0,1,0]
        w=np.array([[1,3,1,1],[0,1,0,1]])
        values=sensitivities(p,y,w,[.9])[:,0]
        self.assertAlmostEqual(values[0],.5+.5*(.1/.75))
        self.assertTrue(np.isnan(values[1]))

    def test_batch_size_does_not_change_result(self):
        rng=np.random.default_rng(8)
        p=rng.random(80);y=np.tile([0,1],40);w=rng.exponential(size=(75,80))
        np.testing.assert_allclose(sensitivities(p,y,w,batch_size=7),sensitivities(p,y,w,batch_size=32))

    def test_export_uses_matched_patients_and_paired_draws(self):
        import pandas as pd
        from unittest.mock import patch
        from pathlib import Path
        from opera.run.export_test_roc_points import process
        ids=[str(i) for i in range(80)];y=np.tile([0,1],40)
        frames=[pd.DataFrame(dict(subject_id=ids,model=model,label=y,probability=p,
                                 ipcw_weight=1.,split='held_out',seed=42,cohort='C',outcome='O',horizon_days=365))
                for model,p in [('A',y*.8+.1),('B',(1-y)*.8+.1)]]
        context={'performance_support':{'min_cases':20,'min_controls':20},
                 'draws':{('held_out',42,'C'):({s:i for i,s in enumerate(ids)},np.ones((20,80)))}}
        with patch('pandas.read_parquet',return_value=pd.concat(frames)):
            points,pairs,coverage,acc=process([Path('fake.parquet')],context,['A','B'],[.8,.9])
        self.assertEqual(len(points),4)
        self.assertEqual(len(pairs),2)
        self.assertTrue(all(row['gain']==1 for row in pairs))
        self.assertEqual(coverage[0]['status'],'estimated')
        self.assertEqual(len(acc),6)

    def test_export_does_not_silently_intersect_mismatched_populations(self):
        import pandas as pd
        from unittest.mock import patch
        from pathlib import Path
        from opera.run.export_test_roc_points import process
        frame=pd.DataFrame(dict(subject_id=['1','2','1'],model=['A','A','B'],label=[1,0,1],
            probability=[.8,.2,.8],ipcw_weight=1.,split='held_out',seed=42,cohort='C',outcome='O',horizon_days=365))
        with patch('pandas.read_parquet',return_value=frame):
            points,pairs,coverage,acc=process([Path('fake')],{},['A','B'],[.9])
        self.assertFalse(points)
        self.assertEqual(coverage[0]['status'],'unmatched_observable_population')


if __name__=='__main__':unittest.main()
