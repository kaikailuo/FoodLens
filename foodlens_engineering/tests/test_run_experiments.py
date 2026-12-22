"""CPU-only orchestration contract tests; no Torch imports, weights or GPU use."""
import contextlib
import fcntl
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from scripts import run_experiments as run


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.qconfig = self.root / 'qwen.json'
        run.write(self.qconfig, run.read(run.BASE / 'configs/qwen.json'))
        self.args = run.parser().parse_args(['core', '--output-root', str(self.root / 'out'),
                                           '--qwen-config', str(self.qconfig)])
        self.args.caption_a_dir = self.args.output_root / 'caption-a'

    def test_core_topology_and_formal_test_commands(self):
        plan = run.make_plan(self.args)
        self.assertEqual([x['experiment'] for x in plan],
                         ['caption-a', 'caption-b', 'hybrid-transfer', 'qwen-lora', 'qwen-pair'])
        for item in plan:
            self.assertTrue(any('evaluate' in s['name'] for s in item['stages']))
            for stage in item['stages']:
                self.assertNotIn('--samples', stage['command'])
                self.assertFalse(any('judge' in t for t in stage['command']))
        hybrid = plan[2]['stages'][0]['command']
        self.assertEqual(hybrid[hybrid.index('--initialize') + 1], str(self.args.caption_a_dir / 'best.pt'))
        for item in plan[3:]:
            stage = next(s for s in item['stages'] if '--adapter' in s['command'])
            self.assertTrue(stage['command'][stage['command'].index('--adapter') + 1].endswith('/trainer/best.json'))

    def test_all_and_scst_dependencies(self):
        ordered = run.order(['all'])
        self.assertEqual(set(ordered), set(run.NAMES))
        for name in ordered:
            for dep in run.DEPS.get(name, []):
                self.assertLess(ordered.index(dep), ordered.index(name))
        self.assertEqual(run.order(['scst']), ['caption-a', 'ce-continue', 'scst'])
        run.validate_budget()

    def test_rgb_manifest_drops_answers_and_other_splits(self):
        source = self.root / 'input.jsonl'
        source.write_text('\n'.join(json.dumps(r) for r in [
            {'id': 'train', 'image': 't.png', 'split': 'train', 'caption': 'secret'},
            {'id': 'test', 'image': 'x.png', 'split': 'test', 'caption': 'secret', 'metadata': {'target': 3}}]))
        self.assertEqual(run.rgb_manifest(source, True), [{'id': 'test', 'image': 'x.png'}])
        source.write_text(json.dumps({'dish_id': 'a', 'image': 'a.png', 'target': {'items': []}}))
        self.assertEqual(run.rgb_manifest(source), [{'id': 'a', 'image': 'a.png'}])

    def test_dry_run_has_no_writes(self):
        cmd = [sys.executable, str(run.BASE / 'scripts/run_experiments.py'), 'core', '--dry-run',
               '--output-root', str(self.args.output_root), '--qwen-config', str(self.qconfig)]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(result.stdout)['order'][-1], 'qwen-pair')
        self.assertFalse(self.args.output_root.exists())

    def test_running_caption_is_refused_before_writes(self):
        self.args.caption_a_dir.mkdir(parents=True)
        run.write(self.args.caption_a_dir / 'train_status.json', {'status': 'running', 'pid': __import__('os').getpid()})
        with self.assertRaisesRegex(RuntimeError, 'running'):
            run.execute(self.args, run.make_plan(self.args))
        self.assertFalse((self.args.output_root / 'manifests').exists())

    def test_native_resume_removes_initialize(self):
        out = self.root / 'scst'
        out.mkdir()
        (out / 'last.pt').write_bytes(b'trusted-test-placeholder')
        self.args.resume = True
        cmd = run.resume_command({'out': str(out), 'experiment': 'scst'},
                                 {'name': 'train', 'command': ['train', '--initialize', 'a/best.pt']}, self.args)
        self.assertNotIn('--initialize', cmd)
        self.assertEqual(cmd[-2:], ['--resume', str(out / 'last.pt')])
        self.args.resume = False
        with self.assertRaisesRegex(ValueError, '--resume'):
            run.resume_command({'out': str(out), 'experiment': 'scst'},
                               {'name': 'train', 'command': ['train']}, self.args)

    def test_success_skip_and_changed_output_rejection(self):
        target = self.root / 'prediction.json'
        control = self.root / 'control'
        item = {'out': str(self.root / 'exp'), 'control': str(control), 'experiment': 'test'}
        stage = {'name': 'test-predict', 'command': [sys.executable, '-c',
                  'import pathlib; pathlib.Path(' + repr(str(target)) + ').write_text("ok")'], 'outputs': [str(target)]}
        state = {'stages': {}}
        with (self.root / 'lock').open('a+') as lock, contextlib.redirect_stdout(io.StringIO()):
            fcntl.flock(lock, fcntl.LOCK_EX)
            run.run_stage(item, stage, state, control / 'status.json', self.args, lock)
            self.assertEqual(state['stages']['test-predict']['status'], 'completed')
            run.run_stage(item, stage, state, control / 'status.json', self.args, lock)
            self.assertEqual(len(state['stages']['test-predict']['attempts']), 1)
            target.write_text('tampered')
            with self.assertRaisesRegex(ValueError, 'changed'):
                run.run_stage(item, stage, state, control / 'status.json', self.args, lock)

    def test_failure_is_persisted_and_retry_preserves_partial_output(self):
        target = self.root / 'prediction.json'
        control = self.root / 'control'
        item = {'out': str(self.root / 'exp'), 'control': str(control), 'experiment': 'test'}
        stage = {'name': 'test-predict', 'command': [sys.executable, '-c',
                  'import pathlib; pathlib.Path(' + repr(str(target)) + ').write_text("partial"); raise SystemExit(9)'],
                 'outputs': [str(target)]}
        state = {'stages': {}}
        with (self.root / 'lock').open('a+') as lock, contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, 'exit 9'):
                run.run_stage(item, stage, state, control / 'status.json', self.args, lock)
            self.assertEqual(run.read(control / 'status.json')['stages']['test-predict']['status'], 'failed')
            self.args.resume = True
            with self.assertRaises(RuntimeError):
                run.run_stage(item, stage, state, control / 'status.json', self.args, lock)
        self.assertEqual((control / 'attempts/test-predict-2/prediction.json').read_text(), 'partial')

    def test_summary_retains_previous_invocation_and_blocks_dependency(self):
        root = self.args.output_root
        old = {'experiment': 'caption-b', 'control': str(root / '.runner/caption-b'), 'out': str(root / 'caption-b')}
        run.write(Path(old['control']) / 'identity.json', {'plan': old})
        run.write(Path(old['control']) / 'status.json', {'status': 'completed', 'stages': {}})
        current = [{'experiment': 'caption-a', 'control': str(root / '.runner/caption-a'), 'out': str(root / 'caption-a')},
                   {'experiment': 'hybrid-transfer', 'control': str(root / '.runner/hybrid-transfer'), 'out': str(root / 'hybrid-transfer')}]
        run.write(Path(current[0]['control']) / 'status.json', {'status': 'failed', 'stages': {}})
        run.summarize(self.args, current)
        summary = {r['experiment']: r for r in run.read(root / 'summary.json')}
        self.assertEqual(summary['caption-b']['status'], 'completed')
        self.assertEqual(summary['hybrid-transfer']['status'], 'blocked')
        self.assertTrue((root / 'summary.csv').exists())

    def test_adopt_completed_a_checks_provenance_and_does_not_retrain(self):
        out = self.args.caption_a_dir
        item = run.make_plan(self.args)[0]
        run.write(out / 'train_status.json', {'status': 'completed', 'exit_code': 0, 'seconds': 12})
        run.write(out / 'provenance/config.json', item['config'])
        run.write(out / 'provenance/source_hashes.json', run.source_hashes())
        run.write(out / 'provenance/data_hashes.json', {})
        (out / 'best.pt').write_bytes(b'test-best')
        (out / 'last.pt').write_bytes(b'test-last')
        state = {'stages': {}}
        run.adopt_caption(self.args, item, state)
        self.assertTrue(state['stages']['train']['adopted'])
        self.assertEqual(state['stages']['train']['status'], 'completed')
        run.write(out / 'provenance/config.json', {'seed': 7})
        with self.assertRaisesRegex(ValueError, 'fingerprint differs'):
            run.adopt_caption(self.args, item, {'stages': {}})

    def test_lock_busy_starts_nothing(self):
        base = self.root / 'repo'
        (base / 'artifacts').mkdir(parents=True)
        with (base / 'artifacts/.experiments.gpu.lock').open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with patch.object(run, 'BASE', base), self.assertRaisesRegex(RuntimeError, 'lock busy'):
                run.execute(self.args, [])
        self.assertFalse(self.args.output_root.exists())


if __name__ == '__main__':
    unittest.main()
