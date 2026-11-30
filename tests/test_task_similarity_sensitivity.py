import unittest
import numpy as np
from opera.evaluation.task_similarity_sensitivity import base_endpoint, overlap_mask, sensitivities, within_between


class TaskSimilaritySensitivityTests(unittest.TestCase):
    def test_grade_and_release_aliases(self):
        self.assertEqual(base_endpoint('anemia_g2plus'),base_endpoint('anemia_g3plus'))
        self.assertEqual(base_endpoint('sodium_below_125_mmol_l'),base_endpoint('hyponatremia_g2plus'))
        self.assertEqual(base_endpoint('alp_elevation_legacy_tier2plus'),base_endpoint('alp_elevation_legacy_tier3plus'))

    def test_nested_composite_overlap(self):
        names=['anemia_g2plus','severe_cytopenia','infection_diagnosis_or_antimicrobial_use_composite','sepsis','dialysis']
        definitions={'severe_cytopenia':['anemia_g3plus'],
                     'infections_all_definitions':['serious_infection_composite'],
                     'serious_infection_composite':['sepsis']}
        mask=overlap_mask(names,definitions)
        self.assertTrue(mask[0,1]);self.assertTrue(mask[2,3]);self.assertFalse(mask[0,4])

    def test_mask_excludes_related_pairs_not_moves_them_between(self):
        a=np.array([[1,.99,.1,.1],[.99,1,.1,.1],[.1,.1,1,.5],[.1,.1,.5,1]])
        keep=~overlap_mask(['a_g2plus','a_g3plus','b','c'],{})
        r=within_between(a,['X','X','Y','Y'],keep,permutations=10)
        self.assertAlmostEqual(r['within'],.5)
        self.assertEqual(r['n_within_pairs'],1);self.assertEqual(r['n_between_pairs'],4)

    def test_strict_collapses_grades_and_removes_composites(self):
        names=['a_g2plus','a_g3plus','b','c','d','combo'];families=dict(zip(names,['X','X','X','Y','Y','X']))
        a=np.full((6,6),.1);np.fill_diagonal(a,1)
        rows,_,groups=sensitivities(a,names,families,{'combo':['b','c']},permutations=10)
        self.assertEqual(set(groups),{'a','b','c','d'})
        self.assertEqual(rows[-1]['n_units'],4)
        self.assertEqual(rows[-1]['n_within_pairs'],2)

    def test_cross_family_variants_rejected(self):
        with self.assertRaises(ValueError):
            sensitivities(np.eye(2),['a_g2plus','a_g3plus'],{'a_g2plus':'X','a_g3plus':'Y'},{},10)

    def test_missing_data_is_not_zero(self):
        r=within_between(np.full((3,3),np.nan),['X','X','Y'],permutations=10)
        self.assertEqual(r['status'],'insufficient_pairs')


if __name__=='__main__':unittest.main()
