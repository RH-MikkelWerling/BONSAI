import unittest
import numpy as np
from opera.run.export_correction_diagnostics import anchored_displacements


class Projection:
    def transform(self,x):return np.asarray(x)[:,:2]+[10.,-5.]


class CorrectionProjectionTests(unittest.TestCase):
    def test_unchanged_vectors_have_zero_corrected_arrows_despite_null_offset(self):
        x=np.array([[1.,2.,3.],[4.,5.,6.]])
        parts={'shared':x,'read':x[:,None].copy(),'final':x[:,None].copy(),
               'isolated_global':x[:,None].copy()}
        a=x[:,:2].copy();r=anchored_displacements(Projection(),parts,['outcome'],a)
        for key in ['total','reading','corrections','isolated_global']:
            start,end=r['outcome',key];np.testing.assert_allclose(end-start,0)
        np.testing.assert_allclose(r['outcome','projection_null'][1]-a,[[10,-5],[10,-5]])

    def test_reading_and_combined_correction_telescope(self):
        x=np.array([[1.,2.,3.],[4.,5.,6.]])
        parts={'shared':x,'read':(x+[.1,.2,0])[:,None],
               'final':(x+[.4,.7,0])[:,None],
               'isolated_global':(x+[.2,.3,0])[:,None]}
        r=anchored_displacements(Projection(),parts,['outcome'],x[:,:2])
        delta=lambda key:r['outcome',key][1]-r['outcome',key][0]
        np.testing.assert_allclose(delta('total'),delta('reading')+delta('corrections'))
        np.testing.assert_allclose(delta('isolated_global'),[[.1,.1],[.1,.1]])


if __name__=='__main__':unittest.main()
