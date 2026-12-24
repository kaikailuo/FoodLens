"""Training prompt configuration, expanded-prefix supervision and resume regression."""
import argparse,json,tempfile,unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import torch
from PIL import Image
from foodlens.extensions import qwen_messages,get_nutrition_prompt
from foodlens.qwen import QwenCollator,QwenConfig,QwenTrainConfig
from foodlens.qwen_training import training_prompt_provenance,validate_prompt_resume,run_qwen_training,load_adapter
from foodlens import commands,qwen_training
from test_engineering import tiny_qwen_components,record,fixtures,ART

class TrainingPromptTests(unittest.TestCase):
    def test_cli_defaults_and_independent_choices(self):
        parser=argparse.ArgumentParser();commands.add_commands(parser.add_subparsers())
        base=['qwen-train','--qwen-config','q','--config','c','--train-annotations','t','--val-annotations','v','--out','o']
        for extra,expected in [([],('P0','P0')),(['--train-prompt-id','P2-Completion'],('P2-Completion','P0')),(['--validation-prompt-id','P2-Completion'],('P0','P2-Completion'))]:
            args=parser.parse_args(base+extra)
            with patch.object(qwen_training,'load_qwen_config'),patch.object(qwen_training,'load_qwen_train_config'),patch.object(qwen_training,'run_qwen_training',return_value={}) as run:
                commands.qwen_train(args)
                self.assertEqual((run.call_args.kwargs['train_prompt_id'],run.call_args.kwargs['validation_prompt_id']),expected)
    def test_prompt_resume_legacy_and_mismatch(self):
        validate_prompt_resume({},training_prompt_provenance())
        for a,b in [('P2-Completion','P0'),('P0','P2-Completion')]:
            with self.assertRaisesRegex(ValueError,'Prompt changed'):validate_prompt_resume({},training_prompt_provenance(a,b))
        current=training_prompt_provenance('P2-Completion','P0');validate_prompt_resume({'prompt_provenance':current},current)
        bad=json.loads(json.dumps(current));bad['training']['prompt_text']+=' changed'
        with self.assertRaises(ValueError):validate_prompt_resume({'prompt_provenance':bad},current)
        self.assertEqual(current['training'],current['validation_loss'])
    def test_real_processor_masks_and_legacy_p0(self):
        with tempfile.TemporaryDirectory(dir=ART) as tmp:
            model,processor=tiny_qwen_components(Path(tmp));image=Image.new('RGB',(16,16));target=record();long=record();long['items']*=3
            samples=[{'image':image,'target':target},{'image':image,'target':long}]
            default=QwenCollator(processor,4096)(samples);explicit=QwenCollator(processor,4096,prompt_id='P0')(samples)
            for key in default:torch.testing.assert_close(default[key],explicit[key],rtol=0,atol=0)
            end=processor.tokenizer.convert_tokens_to_ids('<|im_end|>')
            p2=QwenCollator(processor,4096,prompt_id='P2-Completion')(samples)
            for index,sample in enumerate(samples):
                expected=processor.apply_chat_template(qwen_messages(image,instruction=get_nutrition_prompt('P2-Completion')),tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt')['input_ids'][0]
                active=p2['attention_mask'][index].bool();ids=p2['input_ids'][index][active];labels=p2['labels'][index][active]
                torch.testing.assert_close(ids[:len(expected)],expected)
                stop=len(expected)+int(ids[len(expected):].eq(end).nonzero()[0])+1
                self.assertTrue(labels[:len(expected)].eq(-100).all());self.assertTrue(torch.equal(labels[len(expected):stop],ids[len(expected):stop]));self.assertTrue(labels[stop:].eq(-100).all());self.assertEqual(int(labels[stop-1]),end)
                self.assertEqual(int(labels.eq(end).sum()),1)
                self.assertTrue(p2['labels'][index][~active].eq(-100).all())
                self.assertEqual(processor.tokenizer.decode(labels[labels.ne(-100)][:-1],skip_special_tokens=True),json.dumps(sample['target'],ensure_ascii=False,separators=(',',':')))
            self.assertGreater(p2['input_ids'].shape[1],default['input_ids'].shape[1])
            self.assertEqual(qwen_messages(image)[0]['content'][1]['text'],get_nutrition_prompt('P0'))
    def test_tiny_p2_train_p0_validation_and_legacy_adapter_loading(self):
        with tempfile.TemporaryDirectory(dir=ART) as tmp:
            root=Path(tmp);fixtures(root);base,processor=tiny_qwen_components(root);base.save_pretrained(root/'base');processor.save_pretrained(root/'base')
            q=QwenConfig(model_id=str(root/'base'),device='cpu',precision='fp32',dropout=0.,max_length=4096,max_new_tokens=2,min_pixels=16,max_pixels=64)
            c=QwenTrainConfig(device='cpu',precision='fp32',engineering=True,metrics=['CIDEr-D'],epochs=1,accumulation=4)
            common=dict(train_annotations=root/'train.jsonl',val_annotations=root/'val.jsonl',data_root=root,out=root/'run')
            actual=qwen_training.generate_qwen;seen=[]
            def observe(*args,**kwargs):seen.append(kwargs['instruction']);return actual(*args,**kwargs)
            with patch.object(qwen_training,'generate_qwen',side_effect=observe):run_qwen_training(q,c,train_prompt_id='P2-Completion',validation_prompt_id='P0',**common)
            self.assertEqual(seen,[get_nutrition_prompt('P0')]*2)
            checkpoint=root/'run/checkpoint-1';meta=json.loads((checkpoint/'run.json').read_text());self.assertEqual(meta['prompt_provenance'],training_prompt_provenance('P2-Completion','P0'))
            proto=json.loads((root/'run/validation-1/predictions.jsonl.protocol.json').read_text());self.assertEqual(proto['prompt_id'],'P0');self.assertTrue(proto['checkpoint_binding']['saved_after_same_step_evaluation_before_any_next_optimizer_update']);self.assertEqual(proto['prediction_count'],2)
            fresh,loaded_processor=qwen_training.load_qwen(q);loaded=load_adapter(fresh,checkpoint,q,loaded_processor);self.assertEqual(sum(p.numel() for p in loaded.parameters() if p.requires_grad),0)
            with patch.object(qwen_training,'load_qwen') as load:
                with self.assertRaisesRegex(ValueError,'Prompt changed'):run_qwen_training(q,c,resume=checkpoint,train_prompt_id='P0',**common)
                load.assert_not_called()
            resumed=run_qwen_training(q,replace(c,epochs=2),resume=checkpoint,train_prompt_id='P2-Completion',validation_prompt_id='P0',**common)
            self.assertEqual(resumed['step'],2)
    def test_unknown_prompt_before_model(self):
        with patch.object(qwen_training,'load_qwen') as load:
            with self.assertRaises(ValueError):run_qwen_training(None,None,train_annotations='x',val_annotations='y',data_root='z',out='o',train_prompt_id='unknown')
            load.assert_not_called()
