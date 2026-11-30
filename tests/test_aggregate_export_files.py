import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from opera.evaluation.aggregate_export_files import aggregate_export_paths


class AggregateExportFilesTests(unittest.TestCase):
    def test_only_declared_aggregate_subgroup_tables(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            names=['effect_summaries.csv','stratified_sex_effects.csv','stratified_age_band_models.csv',
                   'patient_subgroups.csv','patient_subgroup_panels.csv','patient_gains.csv',
                   'stratified_sex_patients.csv','patient_attributions_INTERNAL.csv']
            for name in names:(root/name).write_text('value\n')
            actual={p.name for p in aggregate_export_paths(root,{'effect_summaries.csv'})}
            self.assertEqual(actual,set(names[:5]))


if __name__=='__main__':unittest.main()
