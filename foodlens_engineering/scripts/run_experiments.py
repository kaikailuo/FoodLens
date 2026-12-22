"""Serial formal experiment runner. Planning/tests use only the Python standard library.

Run from any directory; commands execute in foodlens_engineering. No Judge calls.
"""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import tarfile
import time

BASE = Path(__file__).resolve().parents[1]
METRICS = ['BLEU-4', 'METEOR', 'ROUGE-L', 'CIDEr-D']
NAMES = ['caption-a', 'caption-b', 'caption-b-global', 'hybrid-transfer',
         'hybrid-imagenet', 'qwen-lora', 'qwen-pair', 'ce-continue', 'scst', 'caption-cache']
DEPS = {'hybrid-transfer': ['caption-a'], 'ce-continue': ['caption-a'],
        'scst': ['caption-a', 'ce-continue'], 'qwen-pair': ['qwen-lora'],
        'caption-cache': ['caption-a', 'caption-b', 'caption-b-global']}
PRESETS = {'task1': ['caption-a', 'caption-b', 'caption-b-global', 'ce-continue', 'scst', 'caption-cache'],
           'task2': ['hybrid-transfer', 'hybrid-imagenet', 'qwen-lora', 'qwen-pair'],
           'core': ['caption-a', 'caption-b', 'hybrid-transfer', 'qwen-lora', 'qwen-pair'],
           'all': NAMES}
CONFIGS = {'caption-a': 'train_caption_a', 'caption-b': 'train_caption_b',
           'caption-b-global': 'train_caption_b_global', 'hybrid-transfer': 'train_hybrid',
           'hybrid-imagenet': 'train_hybrid', 'qwen-lora': 'train_qwen',
           'ce-continue': 'train_ce_continue', 'scst': 'train_scst'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def rows(path):
    with Path(path).open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def order(selected):
    result = []
    def visit(name):
        if name in result:
            return
        for dep in DEPS.get(name, []):
            visit(dep)
        result.append(name)
    for name in selected:
        for item in PRESETS.get(name, [name]):
            visit(item)
    return result


def rgb_manifest(source, caption=False):
    result = [{'id': r['id'] if caption else r['dish_id'], 'image': r['image']}
              for r in rows(source) if not caption or r['split'] == 'test']
    if not result or len({r['id'] for r in result}) != len(result):
        raise ValueError('empty test split or duplicate test IDs')
    return result


def paths(args, name):
    out = args.caption_a_dir if name == 'caption-a' else args.output_root / name
    return out, args.output_root / '.runner' / name


def make_plan(args):
    plan = []
    caption = args.data_root / 'caption_manifest.jsonl'
    ann = args.data_root / 'annotations'
    manifest = args.output_root / 'manifests'
    a = paths(args, 'caption-a')[0] / 'best.pt'
    cli = [sys.executable, '-u', '-m', 'foodlens.cli']
    def command(name, *tokens):
        return cli + [name] + [str(t) for t in tokens]
    for name in order(args.experiments):
        out, control = paths(args, name)
        stages = []
        def add(stage, cmd, outputs):
            stages.append({'name': stage, 'command': cmd, 'outputs': [str(p) for p in outputs]})
        config = read(BASE / 'configs' / (CONFIGS[name] + '.json')) if name in CONFIGS else None
        if config:
            config['seed'] = args.seed
        qconfig = None
        if name in ('qwen-lora', 'qwen-pair'):
            qconfig = read(args.qwen_config)
            qconfig['seed'] = args.seed
        cp = control / 'config.json'
        qp = control / 'qwen_config.json'
        if name in CONFIGS:
            if name == 'qwen-lora':
                trainer = out / 'trainer'
                cmd = command('qwen-train', '--config', cp, '--qwen-config', qp,
                              '--train-annotations', ann / 'train.jsonl', '--val-annotations', ann / 'val.jsonl',
                              '--data-root', args.data_root, '--out', trainer)
                add('train', cmd, [trainer / 'best.json', trainer / 'last.json'])
            else:
                cmd = command('train', '--config', cp, '--data-root', args.data_root, '--out', out)
                if name.startswith('hybrid'):
                    cmd += ['--train-annotations', str(ann / 'train.jsonl'), '--val-annotations', str(ann / 'val.jsonl')]
                else:
                    cmd += ['--manifest', str(caption)]
                if name in ('hybrid-transfer', 'ce-continue', 'scst'):
                    cmd += ['--initialize', str(a)]
                if name == 'scst':
                    df = out / 'train_df.json'
                    add('train-df', command('build-df', '--manifest', caption, '--out', df), [df])
                    cmd += ['--df-cache', str(df)]
                add('train', cmd, [out / 'best.pt', out / 'last.pt'])
        def evaluate(stage, prediction, destination, is_caption):
            if is_caption:
                cmd = command('evaluate-caption', '--manifest', caption, '--split', 'test',
                              '--predictions', prediction, '--out', destination, '--metrics', *METRICS)
            else:
                cmd = command('evaluate', '--annotations', ann / 'test.jsonl', '--predictions', prediction,
                              '--out', destination, '--text-metrics', *METRICS)
            add(stage, cmd, [destination])
        if name in CONFIGS and name != 'qwen-lora':
            is_caption = not name.startswith('hybrid')
            prediction = out / 'test.jsonl'
            add('test-predict', command('predict', '--checkpoint', out / 'best.pt', '--manifest',
                manifest / ('caption_test_rgb.jsonl' if is_caption else 'nutrition_test_rgb.jsonl'),
                '--data-root', args.data_root, '--device', 'cuda', '--out', prediction), [prediction])
            evaluate('test-evaluate', prediction, out / 'test_metrics.json', is_caption)
        if name == 'qwen-lora':
            prediction = out / 'test.jsonl'
            add('test-predict', command('qwen-predict', '--qwen-config', qp, '--adapter', out / 'trainer/best.json',
                '--manifest', manifest / 'nutrition_test_rgb.jsonl', '--data-root', args.data_root, '--out', prediction), [prediction])
            evaluate('test-evaluate', prediction, out / 'test_metrics.json', False)
        if name == 'qwen-pair':
            add('test-pair', command('qwen-pair', '--qwen-config', qp, '--adapter',
                paths(args, 'qwen-lora')[0] / 'trainer/best.json', '--manifest', manifest / 'nutrition_test_rgb.jsonl',
                '--data-root', args.data_root, '--out', out),
                [out / 'original.jsonl', out / 'finetuned.jsonl', out / 'pair.json'])
            for variant in ('original', 'finetuned'):
                evaluate(variant + '-evaluate', out / (variant + '.jsonl'), out / (variant + '_metrics.json'), False)
        if name == 'caption-cache':
            for source in ('caption-a', 'caption-b', 'caption-b-global'):
                src = paths(args, source)[0]
                prediction = out / (source + '.jsonl')
                add(source + '-predict', command('predict', '--checkpoint', src / 'best.pt',
                    '--manifest', manifest / 'caption_test_rgb.jsonl', '--data-root', args.data_root,
                    '--device', 'cuda', '--gru-cache-enabled', '--transformer-kv-cache-enabled',
                    '--out', prediction), [prediction])
                evaluate(source + '-evaluate', prediction, out / (source + '_metrics.json'), True)
        plan.append({'experiment': name, 'dependencies': DEPS.get(name, []), 'out': str(out),
                     'control': str(control), 'config': config, 'qwen_config': qconfig, 'stages': stages})
    return plan


def validate_budget():
    ce = read(BASE / 'configs/train_ce_continue.json')
    scst = read(BASE / 'configs/train_scst.json')
    for key in ('seed', 'epochs', 'batch_size', 'accumulation', 'updates_per_epoch', 'patience'):
        if ce[key] != scst[key]:
            raise ValueError('CE/SCST update budget differs: ' + key)
    if ce['updates_per_epoch'] is None or ce['patience'] <= ce['epochs']:
        raise ValueError('CE/SCST need fixed update budget and no early stop within budget')


def source_hashes():
    files = sorted((BASE / 'foodlens').rglob('*.py')) + sorted((BASE / 'configs').glob('*.json'))
    return {str(p.relative_to(BASE)): sha(p) for p in files}


def identity(args, item):
    files = [args.data_root / 'caption_manifest.jsonl', args.data_root / 'caption_data_lock.json',
             args.data_root / 'caption_sha256sums.txt']
    files += [args.data_root / 'annotations' / (s + '.jsonl') for s in ('train', 'val', 'test')]
    value = {'seed': args.seed, 'config': item['config'], 'qwen_config': item['qwen_config'],
             'source': source_hashes(), 'data_hashes': {str(p): sha(p) for p in files},
             'runner_sha256': sha(__file__), 'data_root': str(args.data_root),
             'caption_a_dir': str(args.caption_a_dir), 'plan': item}
    return value


def alive(pid):
    try:
        os.kill(pid, 0)
        return Path('/proc', str(pid), 'stat').read_text().split()[2] != 'Z'
    except (OSError, ValueError):
        return False


def wait_caption(args):
    status_path = args.caption_a_dir / 'train_status.json'
    if not status_path.exists():
        return
    while True:
        status = read(status_path)
        if status['status'] != 'running':
            if status['status'] != 'completed' and not args.resume:
                raise RuntimeError('Caption A failed; inspect log and use --resume explicitly')
            return
        if not alive(status['pid']):
            if not args.resume:
                raise RuntimeError('Caption A exited without final status; --resume required')
            return
        if not args.wait_caption_a:
            raise RuntimeError('Caption A is running; refusing duplicate or concurrent GPU work. Use --wait-caption-a.')
        print('Waiting for existing Caption A (CPU only)...', flush=True)
        time.sleep(30)


def adopt_caption(args, item, state):
    out = Path(item['out'])
    status_file = out / 'train_status.json'
    if item['experiment'] != 'caption-a' or not status_file.exists():
        return
    prov = out / 'provenance'
    if read(prov / 'config.json') != item['config'] or read(prov / 'source_hashes.json') != source_hashes():
        raise ValueError('existing Caption A config/source fingerprint differs')
    for path, digest in read(prov / 'data_hashes.json').items():
        if sha(path) != digest:
            raise ValueError('existing Caption A data hash differs: ' + path)
    status = read(status_file)
    if status['status'] == 'completed' and status.get('exit_code') == 0 and 'train' not in state['stages']:
        outputs = [out / 'best.pt', out / 'last.pt']
        state['stages']['train'] = {'status': 'completed', 'adopted': True,
            'seconds': status['seconds'], 'outputs': {str(p): sha(p) for p in outputs},
            'log': str(out / 'train.log'), 'provenance': str(prov)}


def check_outputs(stage):
    for path, digest in stage.get('outputs', {}).items():
        if not Path(path).is_file() or sha(path) != digest:
            raise ValueError('completed stage output missing/changed: ' + path)


def resume_command(item, stage, args):
    cmd = list(stage['command'])
    if stage['name'] != 'train':
        return cmd
    out = Path(item['out'])
    cp = out / ('trainer/last.json' if item['experiment'] == 'qwen-lora' else 'last.pt')
    if cp.exists():
        if not args.resume:
            raise ValueError('checkpoint exists; --resume required: ' + str(cp))
        if '--initialize' in cmd:
            i = cmd.index('--initialize')
            del cmd[i:i+2]
        cmd += ['--resume', str(cp)]
    elif (out / ('trainer/run.json' if item['experiment'] == 'qwen-lora' else 'run.json')).exists():
        raise ValueError('incomplete training has no saved checkpoint; preserve it and choose a new output root')
    return cmd


def run_stage(item, stage, state, state_file, args, gpu_lock):
    name = stage['name']
    previous = state['stages'].get(name, {})
    if previous.get('status') == 'completed':
        check_outputs(previous)
        return
    if previous and not args.resume:
        raise ValueError('unfinished stage requires --resume: ' + name)
    cmd = resume_command(item, stage, args)
    control = Path(item['control'])
    attempt = len(previous.get('attempts', [])) + 1
    archive = control / 'attempts' / (name + '-' + str(attempt))
    archive.mkdir(parents=True, exist_ok=False)
    # Preserve incomplete inference/evaluation outputs instead of silently replacing them.
    if name != 'train':
        for path in stage['outputs']:
            p = Path(path)
            for candidate in (p, Path(str(p) + '.protocol.json')):
                if candidate.exists():
                    candidate.rename(archive / candidate.name)
    log = archive / 'command.log'
    input_hashes = {}
    for flag in ('--checkpoint', '--initialize', '--adapter', '--resume'):
        if flag in cmd:
            path = Path(cmd[cmd.index(flag) + 1])
            input_hashes[str(path)] = sha(path)
            if path.suffix == '.json' and 'checkpoint' in read(path):
                folder = path.parent / read(path)['checkpoint']
                input_hashes.update({str(p): sha(p) for p in folder.rglob('*') if p.is_file()})
    attempt_state = {'input_hashes': input_hashes, 'command': cmd, 'started_at': time.time(), 'log': str(log), 'status': 'running'}
    record = {'status': 'running', 'attempts': previous.get('attempts', []) + [attempt_state]}
    state['stages'][name] = record
    write(state_file, state)
    start = time.monotonic()
    print(item['experiment'] + '/' + name + ': ' + shlex.join(cmd), flush=True)
    # Child retains the lock if the runner is killed; no new job can overlap it.
    with log.open('ab') as stream:
        child = subprocess.Popen(cmd, cwd=BASE, stdout=stream, stderr=subprocess.STDOUT,
                                 pass_fds=(gpu_lock.fileno(),), start_new_session=True)
        attempt_state['pid'] = child.pid
        write(state_file, state)
        try:
            code = child.wait()
        except BaseException:
            os.killpg(child.pid, signal.SIGTERM)
            child.wait()
            attempt_state.update(status='interrupted', seconds=time.monotonic()-start)
            record['status'] = 'interrupted'
            write(state_file, state)
            raise
    attempt_state.update(exit_code=code, seconds=time.monotonic()-start,
                         status='completed' if code == 0 else 'failed')
    record.update(status='failed' if code else 'verifying', seconds=sum(a.get('seconds', 0) for a in record['attempts']))
    write(state_file, state)
    if code:
        raise RuntimeError('stage failed (exit %s), see %s' % (code, log))
    try:
        outputs = list(stage['outputs'])
        if name == 'train' and item['experiment'] == 'qwen-lora':
            for pointer in list(outputs):
                folder = Path(pointer).parent / read(pointer)['checkpoint']
                if not folder.resolve().is_relative_to(Path(item['out']).resolve()):
                    raise ValueError('adapter pointer escapes output directory')
                outputs.extend(str(p) for p in folder.rglob('*') if p.is_file())
        record['outputs'] = {p: sha(p) for p in outputs}
    except (OSError, ValueError, KeyError):
        record['status'] = 'failed'
        write(state_file, state)
        raise
    record['status'] = 'completed'
    write(state_file, state)


def compare_cache(args, item):
    result = {}
    for name in ('caption-a', 'caption-b', 'caption-b-global'):
        reference = rows(paths(args, name)[0] / 'test.jsonl')
        cached = rows(Path(item['out']) / (name + '.jsonl'))
        fields = ('id', 'caption', 'raw_token_ids', 'status', 'truncated', 'eos')
        equal = [{k: r.get(k) for k in fields} for r in reference] == [{k: r.get(k) for k in fields} for r in cached]
        result[name] = {'full_test_outputs_equal': equal, 'samples': len(cached)}
        if not equal:
            raise ValueError('cache changed full-test predictions: ' + name)
    write(Path(item['out']) / 'cache_comparison.json', result)


def actual_updates(args, name):
    epochs = rows(paths(args, name)[0] / 'epochs.jsonl')
    if not epochs:
        raise ValueError('no completed epochs: ' + name)
    return epochs[-1]['update']


def summarize(args, plan):
    # Retain results from earlier invocations under this output root.
    plan = list(plan)
    selected = {item['experiment'] for item in plan}
    for path in sorted((args.output_root / '.runner').glob('*/identity.json')):
        previous = read(path)['plan']
        if previous['experiment'] not in selected:
            plan.append(previous)
            selected.add(previous['experiment'])
    result = []
    for item in plan:
        state_file = Path(item['control']) / 'status.json'
        state = read(state_file) if state_file.exists() else {'status': 'pending', 'stages': {}}
        metrics = {p.name: read(p) for p in Path(item['out']).glob('*metrics.json')}
        stages = state.get('stages', {})
        row = {'experiment': item['experiment'], 'status': state['status'], 'output': item['out'],
               'training_seconds': stages.get('train', {}).get('seconds'),
               'evaluation_seconds': sum(v.get('seconds', 0) for k, v in stages.items() if k != 'train'),
               'checkpoints': [str(p) for p in Path(item['out']).glob('*.pt')], 'metrics': metrics,
               'state_file': str(state_file)}
        if item['experiment'] == 'qwen-lora' and (Path(item['out']) / 'trainer/best.json').exists():
            row['checkpoints'].append(str(Path(item['out']) / 'trainer/best.json'))
        result.append(row)
    failed = {r['experiment'] for r in result if r['status'] in ('failed', 'blocked')}
    for row in result:
        if row['status'] == 'pending' and any(d in failed for d in DEPS.get(row['experiment'], [])):
            row['status'] = 'blocked'
            failed.add(row['experiment'])
    write(args.output_root / 'summary.json', result)
    with (args.output_root / 'summary.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows([{k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                          for k, v in r.items()} for r in result])


def execute(args, plan):
    wait_caption(args)
    lock_path = BASE / 'artifacts/.experiments.gpu.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a+') as gpu_lock:
        try:
            fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('single-GPU experiment lock busy; no experiment started') from None
        args.output_root.mkdir(parents=True, exist_ok=True)
        manifests = args.output_root / 'manifests'
        for name, source, caption in [('caption', args.data_root / 'caption_manifest.jsonl', True),
                                      ('nutrition', args.data_root / 'annotations/test.jsonl', False)]:
            content = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rgb_manifest(source, caption))
            target = manifests / (name + '_test_rgb.jsonl')
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and target.read_text(encoding='utf-8') != content:
                raise ValueError('existing RGB manifest differs: ' + str(target))
            target.write_text(content, encoding='utf-8')
        try:
            for item in plan:
                control = Path(item['control'])
                state_file = control / 'status.json'
                ident = identity(args, item)
                state = read(state_file) if state_file.exists() else {'status': 'pending', 'stages': {}}
                if (control / 'identity.json').exists():
                    if read(control / 'identity.json') != ident:
                        raise ValueError('resume/skip source, data, config or plan mismatch: ' + item['experiment'])
                else:
                    out = Path(item['out'])
                    if out.exists() and any(out.iterdir()) and not (item['experiment'] == 'caption-a' and (out / 'train_status.json').exists()):
                        raise ValueError('unmanaged existing output; refusing overwrite: ' + str(out))
                    write(control / 'identity.json', ident)
                    write(control / 'git.json', {'head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=BASE, text=True).strip(),
                                               'branch': subprocess.check_output(['git', 'branch', '--show-current'], cwd=BASE, text=True).strip()})
                    with (control / 'source.patch').open('w') as stream:
                        subprocess.run(['git', 'diff', '--binary'], cwd=BASE, stdout=stream, check=True)
                    with tarfile.open(control / 'source.tar.gz', 'w:gz') as archive:
                        archive.add(BASE / 'foodlens', arcname='foodlens', filter=lambda t: None if '__pycache__' in t.name else t)
                        archive.add(BASE / 'configs', arcname='configs')
                        archive.add(Path(__file__), arcname='scripts/run_experiments.py')
                if state['status'] == 'completed':
                    for stage in state['stages'].values():
                        check_outputs(stage)
                    print(item['experiment'] + ': completed, verified and skipped', flush=True)
                    continue
                adopt_caption(args, item, state)
                if item['config'] is not None:
                    write(control / 'config.json', item['config'])
                if item['qwen_config'] is not None:
                    write(control / 'qwen_config.json', item['qwen_config'])
                state.update(status='running', pid=os.getpid(), started_at=time.time())
                write(state_file, state)
                try:
                    for stage in item['stages']:
                        run_stage(item, stage, state, state_file, args, gpu_lock)
                        if stage['name'] == 'train' and item['experiment'] in ('ce-continue', 'scst'):
                            actual = actual_updates(args, item['experiment'])
                            config = item['config']
                            count = sum(r['split'] == 'train' for r in rows(args.data_root / 'caption_manifest.jsonl'))
                            batches = (count + config['batch_size'] - 1) // config['batch_size']
                            updates = (batches + config['accumulation'] - 1) // config['accumulation']
                            expected = min(updates, config['updates_per_epoch']) * config['epochs']
                            if actual != expected:
                                raise ValueError('actual update count does not match fixed budget')
                            state['actual_updates'] = actual
                            if item['experiment'] == 'scst' and actual != actual_updates(args, 'ce-continue'):
                                raise ValueError('SCST/CE actual update mismatch')
                    if item['experiment'] == 'caption-cache':
                        compare_cache(args, item)
                    state['status'] = 'completed'
                except BaseException as error:
                    state.update(status='failed', error=str(error))
                    raise
                finally:
                    state['finished_at'] = time.time()
                    write(state_file, state)
        finally:
            summarize(args, plan)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('experiments', nargs='+', choices=NAMES + list(PRESETS))
    p.add_argument('--output-root', type=Path, required=True)
    p.add_argument('--data-root', type=Path, default=BASE.parent / 'data')
    p.add_argument('--caption-a-dir', type=Path, help='adopt an existing formal A with train_status.json and provenance')
    p.add_argument('--qwen-config', type=Path, default=BASE / 'configs/qwen.json')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--dry-run', action='store_true', help='print full JSON plan; no files written or subprocesses run')
    p.add_argument('--resume', action='store_true', help='resume failed stages; completed stages are always verified and skipped')
    p.add_argument('--wait-caption-a', action='store_true', help='wait for the adopted A to exit before taking the GPU lock')
    return p


def main():
    args = parser().parse_args()
    for key in ('output_root', 'data_root', 'qwen_config'):
        setattr(args, key, getattr(args, key).resolve())
    args.caption_a_dir = (args.caption_a_dir or args.output_root / 'caption-a').resolve()
    validate_budget()
    plan = make_plan(args)
    if args.dry_run:
        print(json.dumps({'seed': args.seed, 'order': [i['experiment'] for i in plan],
                          'single_gpu_serial': True, 'test_selection': False, 'plan': plan}, ensure_ascii=False, indent=2))
    else:
        execute(args, plan)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, RuntimeError, OSError) as error:
        print('ERROR: ' + str(error), file=sys.stderr)
        raise SystemExit(1)
