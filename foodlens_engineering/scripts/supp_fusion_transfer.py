"""Replace only the Hybrid vote of B5 with a single T4 model at a time."""
from pathlib import Path

from foodlens.runtime import write_json
from scripts.ensemble import sha
from scripts.loop_integrate import read
from scripts.rgb_nutrition import support
from scripts.supp_fusion import Replay, parser


def replacement(folder, ids, seed):
    # A completed run exports its best-checkpoint free generations. Do not
    # open the evaluation summary or any reference data for this procedure.
    if not (folder / 'summary.json').is_file():
        raise ValueError(f'incomplete transfer run {folder}')
    run = read(folder / 'run.json')
    transfer = run['transfer']
    if (run['train_config']['seed'] != seed or transfer['arm'] != 'T4' or
            transfer['cnn'] != 'B' or not transfer['encoder'] or not transfer['decoder']):
        raise ValueError('wrong transfer arm')
    path = folder / 'predictions.json'
    rows = read(path)
    if [row['id'] for row in rows] != ids:
        raise ValueError('T4 free predictions out of order or incomplete')
    allowed = {'id','raw_token_ids','record','invalid_total_fields','failures','truncated',
               'stop_reason','schema_errors','discarded_unclosed_tokens','status','inference_error'}
    if any(set(row)-allowed for row in rows):
        raise ValueError('unexpected prediction field')
    info = dict(seed=seed, replacement='T4', sha256=sha(path), run_sha256=sha(folder/'run.json'),
                missing=0, truncated=sum(bool(r.get('truncated')) for r in rows),
                empty_or_no_usable_vote=sum(not support([r]) for r in rows))
    return {r['id']:r for r in rows}, info


def main(args):
    replay = Replay(args)
    for seed in (42, 2027, 3407):
        folder = args.out.parent / 'transfer' / 'T4' / str(seed)
        replay.generators['T'], meta = replacement(folder, replay.ids, seed)
        for name, which in [('Full', '1234'), ('V4', '4')]:
            arm = f'{name}_B5T4_{seed}'
            replay.save(arm, which, sources='CDEFT', details=meta)
            print(arm, replay.plans[arm]['sha256'], flush=True)
    write_json(args.out / 'transfer_vote.json', dict(
        design='CDEF + one independently trained Hybrid-B T4. Same denominator of five. No T4 ensembling.',
        candidates=replay.plans))


if __name__ == '__main__':
    main(parser().parse_args())
