"""Mock-only regressions; no model loads, downloads or training."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import torch
from PIL import Image
from foodlens.extensions import FIXED_NUTRITION_INSTRUCTION, P1_CORE_V1_ADDITION, get_nutrition_prompt, qwen_messages
from foodlens.qwen import QwenConfig, generate_qwen
from foodlens import commands, qwen_training as qt
from foodlens.metrics import evaluate_records
from foodlens.schema import TOTAL_FIELDS
from scripts.prepare_prompt_validation import prepare

P0=('Describe this RGB meal as one JSON object with items (name, weight_g), total_weight_g, '
    'total_calories_kcal, protein_g, fat_g, carbohydrate_g. All numeric values must be finite '
    'and nonnegative; units are grams except calories in kcal. Return no extra fields.')
P1=P0+'\n\n'+('When edible food is visible in the image, identify the food items supported by the visual evidence '
    'and provide best-effort estimates of their weights and the meal-level nutrition values.\n\n'
    'Do not use an empty items array or all-zero nutrition values merely to avoid uncertain predictions. '
    'Use an empty items array only when no edible food can be identified.\n\n'
    'Do not invent hidden ingredients or ingredients unsupported by the image.')


def record():
    return {'items':[{'name':'rice','weight_g':10}],**dict.fromkeys(TOTAL_FIELDS,10)}


class Dataset:
    rows=[{'id':'x'}]
    def __getitem__(self,index):
        return {'image':Image.new('RGB',(2,2))}


class PromptTests(unittest.TestCase):
    def test_registry_and_training_default(self):
        self.assertEqual(get_nutrition_prompt(),P0)
        self.assertEqual(FIXED_NUTRITION_INSTRUCTION,P0)
        self.assertEqual(get_nutrition_prompt('P1-Core-v1'),P1)
        self.assertEqual(qwen_messages(None)[0]['content'][1]['text'],P0)
        with self.assertRaises(ValueError): get_nutrition_prompt('P1')

    def test_generate_text_and_greedy_isolation(self):
        processor=Mock(tokenizer=SimpleNamespace(padding_side='right',pad_token_id=0,convert_tokens_to_ids=lambda _:2))
        processor.apply_chat_template.return_value={'input_ids':torch.tensor([[1]]),'attention_mask':torch.tensor([[1]])}
        processor.batch_decode.return_value=['{}']
        model=Mock(device='cpu'); model.generate.return_value=torch.tensor([[1,2]])
        for prompt in (None,P1,None):
            generate_qwen(model,processor,[Image.new('RGB',(2,2))],QwenConfig(),instruction=prompt)
            messages=processor.apply_chat_template.call_args.args[0]
            self.assertEqual(messages[0][0]['content'][1]['text'],P0 if prompt is None else P1)
            self.assertFalse(model.generate.call_args.kwargs['do_sample'])
            self.assertEqual(model.generate.call_args.kwargs['num_beams'],1)
            self.assertEqual(processor.tokenizer.padding_side,'right')

    def test_file_default_explicit_protocol_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); manifest=root/'rgb.jsonl'; manifest.write_text('{"id":"x","image":"x.png"}\n')
            processor=SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=0,convert_tokens_to_ids=lambda _:2))
            with patch.object(qt,'load_qwen',return_value=(Mock(),processor)) as load, \
                 patch.object(qt,'QwenDataset',return_value=Dataset()), \
                 patch.object(qt,'template_hash',return_value='template'), \
                 patch.object(qt,'processor_signature',return_value={}), \
                 patch.object(qt,'environment',return_value={'python':'test'}), \
                 patch.object(qt,'seed_everything'), \
                 patch.object(qt,'load_adapter',return_value=Mock()), \
                 patch.object(qt,'resolve_adapter',return_value=root/'checkpoint'), \
                 patch.object(qt,'generate_qwen',return_value=[{'raw':json.dumps(record())}]) as generate:
                for prompt in ('P0','P1-Core-v1'):
                    out=root/(prompt+'.jsonl')
                    if prompt=='P0':
                        qt.qwen_predict_file(QwenConfig(),manifest,root,out)
                    else:
                        qt.qwen_predict_file(QwenConfig(),manifest,root,out,'best.json',prompt_id=prompt,split='val')
                    self.assertEqual(generate.call_args.kwargs['instruction'],get_nutrition_prompt(prompt))
                    protocol=json.loads(Path(str(out)+'.protocol.json').read_text())
                    self.assertEqual(protocol['prompt_id'],prompt)
                    self.assertEqual(protocol['prompt_text'],get_nutrition_prompt(prompt))
                    for key in ('model_id','model_revision','processor_revision','generation_config','environment','dataset_split'):
                        self.assertIn(key,protocol)
                    self.assertEqual(protocol['adapter'],prompt!='P0')
                    if prompt!='P0':
                        self.assertEqual(protocol['adapter_path'],str(root/'checkpoint'))
                        self.assertEqual(protocol['dataset_split'],'val')
                    before=out.read_bytes(); calls=load.call_count
                    with self.assertRaises(FileExistsError):
                        qt.qwen_predict_file(QwenConfig(),manifest,root,out,prompt_id=prompt)
                    self.assertEqual(load.call_count,calls)
                    self.assertEqual(out.read_bytes(),before)
                self.assertEqual(json.loads((root/'P0.jsonl.protocol.json').read_text())['prompt_text'],P0)
                orphan=root/'orphan.jsonl'; Path(str(orphan)+'.protocol.json').write_text('history')
                calls=load.call_count
                with self.assertRaises(FileExistsError): qt.qwen_predict_file(QwenConfig(),manifest,root,orphan)
                self.assertEqual(load.call_count,calls)

    def test_cli_default_and_forwarding(self):
        parser=argparse.ArgumentParser(); commands.add_commands(parser.add_subparsers())
        for name in ('qwen-predict','qwen-pair'):
            args=[name,'--qwen-config','q.json','--manifest','rgb.jsonl','--out','new','--adapter','best.json']
            self.assertEqual(parser.parse_args(args).prompt_id,'P0')
            parsed=parser.parse_args(args+['--prompt-id','P1-Core-v1','--split','val'])
            with tempfile.TemporaryDirectory() as tmp, patch.object(qt,'load_qwen_config'), patch.object(qt,'qwen_predict_file') as predict, patch.object(commands,'sha256',return_value='fixture'):
                parsed.out=str(Path(tmp)/'new'); parsed.function(parsed)
                self.assertTrue(predict.called)
                self.assertTrue(all(c.kwargs=={'prompt_id':'P1-Core-v1','split':'val'} for c in predict.call_args_list))

    def test_metrics_all_sample_denominator(self):
        zero={'items':[],**dict.fromkeys(TOTAL_FIELDS,0)}
        result=evaluate_records(dict.fromkeys(['ok','zero','missing'],record()),{'ok':{'record':record()},'zero':{'record':zero}})
        self.assertEqual(result['empty_record_rate'],1/3)
        self.assertEqual(result['all_zero_record_rate'],1/3)
        self.assertEqual(result['ingredient_omission_rate'],2/3)
        self.assertEqual(result['ingredient_hallucination_rate'],0)
        self.assertEqual(result['name_macro_f1'],1/3)
        other=record(); other['items']=[{'name':'apple','weight_g':10}]
        result=evaluate_records({'x':record()},{'x':{'record':other}})
        self.assertEqual(result['ingredient_hallucination_rate'],1)
        self.assertEqual(result['ingredient_omission_rate'],1)

    def test_prepare_validation_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); adapter=root/'adapter'; adapter.mkdir()
            for name in ('adapter_config.json','adapter_model.safetensors'): (adapter/name).write_text('fixture')
            (adapter/'protocol.json').write_text(json.dumps({'qwen_config':asdict(QwenConfig())}))
            (root/'image.png').write_bytes(b'fixture')
            annotation=root/'val.jsonl'; row={'dish_id':'x','split':'val','image':'image.png','target':record()}
            annotation.write_text(json.dumps(row)+'\n')
            prepare(annotation,root,adapter,root/'study')
            self.assertEqual(set(json.loads((root/'study/validation_rgb.jsonl').read_text())),{'id','image'})
            lock=json.loads((root/'study/experiment.json').read_text())
            self.assertEqual(lock['prompts']['P1-Core-v1'],P1); self.assertEqual(len(lock['cells']),4)
            with self.assertRaises(FileExistsError): prepare(annotation,root,adapter,root/'study')
            row['split']='test'; annotation.write_text(json.dumps(row)+'\n')
            with self.assertRaises(ValueError): prepare(annotation,root,adapter,root/'other')


if __name__=='__main__': unittest.main()
