"""Prepare a validation-only prompt study; never load models or start inference."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from foodlens.data import read_jsonl, safe_image_path, sha256
from foodlens.extensions import get_nutrition_prompt

# The Stage1 two-prompt study stays frozen as new diagnostic IDs are added.
PROMPT_IDS = ("P0", "P1-Core-v1")
from foodlens.qwen import QwenConfig
from foodlens.qwen_training import resolve_adapter
from foodlens.schema import validate_record


def prepare(annotations, data_root, adapter, out):
    annotations, out = Path(annotations), Path(out)
    rows = read_jsonl(annotations)
    if not rows or any(row.get('split') != 'val' or validate_record(row.get('target')) for row in rows):
        raise ValueError('only valid Nutrition5k validation annotations accepted')
    if len({row['dish_id'] for row in rows}) != len(rows):
        raise ValueError('duplicate validation IDs')
    resolved = resolve_adapter(adapter).resolve()
    protocol = json.loads((resolved/'protocol.json').read_text(encoding='utf-8'))
    # Existing adapter loader requires exact config equality, including model_id.
    config = QwenConfig(**protocol['qwen_config'])
    manifest = [{'id': row['dish_id'], 'image': row['image']} for row in rows]
    images = [{**row, 'sha256': sha256(safe_image_path(data_root, row['image']))} for row in manifest]
    out.mkdir(parents=True, exist_ok=False)
    def save(name, value):
        with (out/name).open('x', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
    with (out/'validation_rgb.jsonl').open('x', encoding='utf-8') as stream:
        for row in manifest:
            stream.write(json.dumps(row, ensure_ascii=False)+'\n')
    save('qwen.json', asdict(config))
    save('experiment.json', {'status':'prepared-only; P1-Core-v1 candidate unvalidated',
        'dataset':'Nutrition5k course validation', 'dataset_split':'val', 'samples':len(rows),
        'annotations_sha256':sha256(annotations), 'manifest_sha256':sha256(out/'validation_rgb.jsonl'),
        'images':images, 'adapter_path':str(resolved), 'adapter_protocol_sha256':sha256(resolved/'protocol.json'),
        'prompts':{key:get_nutrition_prompt(key) for key in PROMPT_IDS},
        'cells':[{'model':model,'prompt_id':prompt} for model in ('original','lora') for prompt in PROMPT_IDS],
        'generation':{'do_sample':False,'num_beams':1,'max_new_tokens':config.max_new_tokens},
        'evaluator':'foodlens.metrics.evaluate_records'})
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations',default='../data/annotations/val.jsonl')
    parser.add_argument('--data-root',default='../data')
    parser.add_argument('--adapter',required=True)
    parser.add_argument('--out',required=True)
    args=parser.parse_args()
    print(prepare(args.annotations,args.data_root,args.adapter,args.out))


if __name__ == '__main__':
    main()
