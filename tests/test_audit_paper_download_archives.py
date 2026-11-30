import gzip
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

spec = importlib.util.spec_from_file_location('audit_downloads', Path(__file__).resolve().parents[1] / 'scripts/audit_paper_download_archives.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class DownloadAuditTests(unittest.TestCase):
    def test_aggregate_tables_and_grid_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'aggregate.zip'
            with ZipFile(path, 'w') as archive:
                archive.writestr('effects.csv', 'outcome,gain,lower,upper\na,0.1,0,0.2\n')
                archive.writestr('grid.csv.gz', gzip.compress(b'model,ix,iy,value\na,1,2,0.3\n'))
                archive.writestr('manifest.json', json.dumps({'patients': 6446, 'status': 'complete'}))
            report = audit.audit_archive(path)
            self.assertTrue(report['automated_check_passed'])
            self.assertEqual(report['tables_checked'], 2)

    def test_nested_patient_content_detected_without_exporting_values(self):
        inner = io.BytesIO()
        with ZipFile(inner, 'w') as archive:
            archive.writestr('table.csv.gz', gzip.compress(b'subject_id,risk\nSECRET_ID,0.3\n'))
            archive.writestr('metadata.json', json.dumps({'patient_ids': ['SECRET_ID']}))
            archive.writestr('cache_INTERNAL/patient.parquet', b'raw')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'outer.zip'
            with ZipFile(path, 'w') as archive:
                archive.writestr('nested.zip', inner.getvalue())
            report = audit.audit_archive(path)
            self.assertFalse(report['automated_check_passed'])
            self.assertGreaterEqual(len(report['issues']), 3)
            self.assertNotIn('SECRET_ID', json.dumps(report))

    def test_bad_archive_is_not_passed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'broken.zip'
            path.write_bytes(b'broken')
            self.assertFalse(audit.audit_archive(path)['automated_check_passed'])


if __name__ == '__main__':
    unittest.main()
