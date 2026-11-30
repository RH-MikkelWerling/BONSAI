"""Queue tests run without a GPU or any patient data."""
import argparse
import json
import importlib.util
import multiprocessing
from pathlib import Path
import tempfile
import time
import types
import unittest
from unittest.mock import patch

from opera.run.interpretation_worker import (
    PatientQueue, claim, digest, progress, run_ig_pass, run_restrictions, write_json,
    ready, restriction_complete, restriction_plan,
)


def fake_cached(directory, rank, meta, compute):
    result = compute()
    cache = Path(directory) / 'patient_cache_INTERNAL' / f'patient-{rank:06d}'
    cache.mkdir(parents=True, exist_ok=True)
    # If a lock failed, concurrent invocations would overwrite this different value.
    with (cache / 'computed_once').open('x') as handle:
        handle.write(str(result['value']))
    write_json(cache / 'complete.json', {'meta': meta, 'hashes': {}, 'wall_seconds': .01})
    return result


def queue_process(directory, start):
    worker = Path(directory) / f'worker-{multiprocessing.current_process().pid}'
    worker.mkdir()
    queue = PatientQueue(directory, fake_cached, worker)
    start.wait()
    for rank in range(20):
        def compute():
            time.sleep(.005)
            return {'value': rank * 7}
        queue(None, rank, {'subject_id': rank}, compute)


def hold_claim(path, ready, stop, shared):
    with claim(path, shared=shared) as owned:
        ready.put(bool(owned))
        stop.wait()


class InterpretationQueueTests(unittest.TestCase):
    def test_dynamic_workers_compute_once_and_reuse_existing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(root / 'attribution_run.json', {'planned_patients': 20})
            fake_cached(root, 0, {'subject_id': 0}, lambda: {'value': 0})
            ctx = multiprocessing.get_context('fork')
            start = ctx.Event()
            workers = [ctx.Process(target=queue_process, args=(tmp, start)) for _ in range(4)]
            for worker in workers:
                worker.start()
            start.set()
            for worker in workers:
                worker.join(15)
                self.assertEqual(worker.exitcode, 0)
            self.assertTrue(progress(root)['complete'])
            for rank in range(20):
                cache = root / 'patient_cache_INTERNAL' / f'patient-{rank:06d}'
                self.assertEqual(int((cache / 'computed_once').read_text()), rank * 7)

    def test_serial_exclusion_and_walltime_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / '.attribution.lock'
            ctx = multiprocessing.get_context('fork')
            ready, stop = ctx.Queue(), ctx.Event()
            worker = ctx.Process(target=hold_claim, args=(path, ready, stop, True))
            worker.start()
            self.assertTrue(ready.get(timeout=5))
            with claim(path) as owned:
                self.assertFalse(owned)
            with claim(path, shared=True) as owned:
                self.assertTrue(owned)
            worker.terminate()
            worker.join(5)
            with claim(path) as owned:
                self.assertTrue(owned)

    def test_cached_roster_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_cached(root, 0, {'subject_id': 1}, lambda: {'value': 0})
            queue = PatientQueue(root, fake_cached, root)
            with self.assertRaisesRegex(ValueError, 'roster'):
                queue(None, 0, {'subject_id': 2}, lambda: self.fail('must not compute'))

    def test_existing_engine_intent_and_baseline_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'baseline_INTERNAL.pt').write_bytes(b'frozen training-only baseline')
            (root / 'baseline_sha256.txt').write_text(digest(root / 'baseline_INTERNAL.pt'))
            settings = {'checkpoint': 'frozen.ckpt', 'config_name': 'locked',
                        'config_dir': '/frozen/config', 'steps': 8, 'seed': 2026}
            write_json(root / 'attribution_intent.json', {'settings': settings})
            write_json(root / 'attribution_run.json', {'planned_patients': 2})
            before = digest(root / 'attribution_intent.json')
            engine = types.ModuleType('opera.run.explain_direct_competing_risk')
            def parser():
                p = argparse.ArgumentParser()
                for name in ('checkpoint', 'config-name', 'output-dir', 'config-dir'):
                    p.add_argument('--' + name)
                p.add_argument('--steps', default=8)
                p.add_argument('--seed', default=2026)
                return p
            engine.build_parser = parser
            engine.cached_explanation = fake_cached
            def run(args):
                self.assertIsNone(args.max_new_patients)
                self.assertEqual(args.steps, 8)
                self.assertEqual(json.loads((args.output_dir / 'attribution_intent.json').read_text()),
                                 {'settings': settings})
                self.assertEqual((args.output_dir / 'baseline_INTERNAL.pt').read_bytes(),
                                 (root / 'baseline_INTERNAL.pt').read_bytes())
                for rank in range(2):
                    self.assertEqual(engine.cached_explanation(args.output_dir, rank,
                        {'subject_id': rank}, lambda: {'value': rank * 7})['tokens'], [])
            engine._run = run
            with patch.dict('sys.modules', {'opera.run.explain_direct_competing_risk': engine}):
                run_ig_pass(root)
            self.assertEqual(digest(root / 'attribution_intent.json'), before)
            self.assertIs(engine.cached_explanation, fake_cached)
            self.assertTrue(progress(root)['complete'])
            self.assertFalse((root / 'patient_attributions_INTERNAL.parquet').exists())

    def test_restrictions_skip_completed_and_use_independent_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'done').mkdir()
            (root / 'done/direct_cr_predictions.parquet').touch()
            tasks = [{'command': ['fake', name], 'output': str(root / name)} for name in ('done', 'todo')]
            import hashlib
            locks = root / 'restriction_claims_INTERNAL'
            locks.mkdir()
            key = hashlib.sha256(str(root / 'done').encode()).hexdigest()
            write_json(locks / (key + '.complete.json'), {
                'command': tasks[0]['command'], 'prediction_sha256': digest(root / 'done/direct_cr_predictions.parquet')})
            def evaluate(cmd, **kwargs):
                (root / cmd[-1]).mkdir(exist_ok=True)
                (root / cmd[-1] / 'direct_cr_predictions.parquet').write_bytes(b'finished')
            with patch('opera.run.interpretation_worker.restriction_plan', return_value=(
                    {'evaluations': tasks}, {})), patch('opera.run.interpretation_worker.subprocess.run', side_effect=evaluate) as run:
                run_restrictions(root)
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.args[0], ['fake', 'todo'])

    def test_partial_restriction_is_not_completed_and_changed_output_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / 'partial'
            out.mkdir()
            prediction = out / 'direct_cr_predictions.parquet'
            prediction.write_bytes(b'partial')
            task = {'command': ['evaluate'], 'output': str(out)}
            self.assertFalse(restriction_complete(root, task))
            import hashlib
            locks = root / 'restriction_claims_INTERNAL'
            locks.mkdir()
            key = hashlib.sha256(str(out).encode()).hexdigest()
            write_json(locks / (key + '.complete.json'), {
                'command': task['command'], 'prediction_sha256': digest(prediction)})
            self.assertTrue(restriction_complete(root, task))
            prediction.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'changed'):
                restriction_complete(root, task)

    def test_helpers_wait_for_finished_pilot_not_just_baseline_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / 'attributions'
            directory.mkdir()
            for name in ('attribution_intent.json', 'attribution_run.json',
                         'baseline_INTERNAL.pt', 'baseline_sha256.txt'):
                (directory / name).touch()
            self.assertFalse(ready(directory))
            write_json(root / 'interpretation_manifest.json', {
                'steps': {'pilot': {'status': 'complete'}}})
            self.assertTrue(ready(directory))

    @unittest.skipUnless(importlib.util.find_spec('yaml'), 'requires PyYAML for real dispatcher integration')
    def test_actual_dispatcher_restriction_plan(self):
        import yaml  # Load before patch.dict restores sys.modules (C loader identity).
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'interpretation.env').write_text('frozen env identity')
            recipe = root / 'attribution.yaml'
            recipe.write_text('run: {split: held_out}\nrestrictions:\n'
                              '  - {id: no_labs, label: Without labs, hide_prefixes: [LABTEST]}\n')
            (root / 'attributions').mkdir()
            (root / 'attributions/attribution_intent.json').write_text('{}')
            env = {'OPERA_PAPER_ROOT': str(root), 'OPERA_PAPER_ANALYSIS_ROOT': str(root),
                   'OPERA_PAPER_ATTRIBUTION_CONFIG': str(recipe),
                   'OPERA_PAPER_ATTRIBUTION_CHECKPOINT': str(root / 'best.ckpt'),
                   'OPERA_PAPER_ATTRIBUTION_CONFIG_NAME': 'R',
                   'OPERA_PAPER_ATTRIBUTION_CONFIG_DIR': str(root)}
            dotenv = types.ModuleType('dotenv')
            dotenv.dotenv_values = lambda path: env
            with patch.dict('sys.modules', {'dotenv': dotenv}):
                plan, _ = restriction_plan(root)
                self.assertEqual([Path(task['output']).name for task in plan['evaluations']], ['full', 'no_labs'])
                self.assertIn('--hide-prefixes', plan['evaluations'][1]['command'])
                self.assertEqual(restriction_plan(root)[0], plan)
                recipe.write_text('changed')
                with self.assertRaisesRegex(ValueError, 'inputs changed'):
                    restriction_plan(root)

    @unittest.skipUnless(importlib.util.find_spec('yaml'), 'coordinator imports PyYAML')
    def test_coordinator_waits_collects_and_finishes_once(self):
        from opera.run import run_final_interpretation as coordinator
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'attributions').mkdir()
            write_json(root / 'attributions/attribution_run.json', {'complete': True})
            report = {'fit': {}, 'steps': {'pilot': {'status': 'complete'}}}
            argv = ['run_final_interpretation', '--national-root', tmp, '--output-dir', tmp,
                    '--distributed-ig', '--execute']
            with patch('sys.argv', argv), patch.object(coordinator, 'prepare', return_value=report), \
                    patch.object(coordinator.subprocess, 'run', return_value=types.SimpleNamespace(returncode=0)) as run, \
                    contextlib.redirect_stdout(io.StringIO()):
                coordinator.main()
            commands = [call.args[0] for call in run.call_args_list]
            self.assertEqual(commands[0][-3:], ['wait', '--workspace', str(root.resolve())])
            self.assertEqual([cmd[4] for cmd in commands[1:]],
                             ['attributions', 'attribution-summary', 'input-restrictions', 'attribution-figures'])
            self.assertTrue(run.call_args_list[3].kwargs['pass_fds'])
            self.assertEqual(json.loads((root / 'interpretation_manifest.json').read_text())['status'], 'complete')


if __name__ == '__main__':
    unittest.main()
