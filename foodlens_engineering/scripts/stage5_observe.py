"""Observe unchanged FoodLens CLI calls; no generation/input/config mutation."""
import sys,time,json,runpy,os
from pathlib import Path
folder=Path(sys.argv[1]);cli_args=sys.argv[2:]
import torch
from foodlens import qwen_training as qt
from foodlens.extensions import get_nutrition_prompt
stream=(folder/'profile.jsonl').open('x')
def event(kind,**data):
    stream.write(json.dumps({'kind':kind,**data})+'\n');stream.flush()
original_load=qt.load_qwen
original_generate=qt.generate_qwen
original_get=qt.QwenDataset.__getitem__
def load(config):
    start=time.perf_counter();model,processor=original_load(config);torch.cuda.synchronize()
    event('load',seconds=time.perf_counter()-start,torch_threads=torch.get_num_threads(),interop_threads=torch.get_num_interop_threads(),model_class=type(model).__name__,adapter_loaded=False)
    template=processor.apply_chat_template
    def apply(*args,**kwargs):
        start=time.perf_counter();result=template(*args,**kwargs);event('preprocess',seconds=time.perf_counter()-start);return result
    processor.apply_chat_template=apply
    generate=model.generate
    def generate_observed(*args,**kwargs):
        torch.cuda.synchronize();start=time.perf_counter();result=generate(*args,**kwargs);torch.cuda.synchronize()
        elapsed=time.perf_counter()-start;count=int(result[:,kwargs['input_ids'].shape[1]:].numel())
        event('decode',seconds=elapsed,tokens=count,batch_size=int(result.shape[0]),do_sample=kwargs['do_sample'],num_beams=kwargs['num_beams'],max_new_tokens=kwargs['max_new_tokens'])
        return result
    model.generate=generate_observed
    return model,processor

def predict(*args,**kwargs):
    start=time.perf_counter()
    try:result=original_generate(*args,**kwargs)
    except RuntimeError as error:
        event("generation_error",error=str(error),error_type=type(error).__name__);raise
    event('sample',seconds=time.perf_counter()-start,instruction=kwargs.get('instruction'),tokens=sum(len(r['raw_token_ids']) for r in result));return result

def get(self,index):
    start=time.perf_counter();result=original_get(self,index);event('image_load',seconds=time.perf_counter()-start,id=result['id']);return result
original_adapter=qt.load_adapter
def adapter_load(model,adapter,config,processor,**kwargs):
    start=time.perf_counter();result=original_adapter(model,adapter,config,processor,**kwargs);torch.cuda.synchronize()
    event('adapter_load',seconds=time.perf_counter()-start,path=str(adapter),model_class=type(result).__name__,active_adapters=result.active_adapters,trainable_parameters=sum(p.numel() for p in result.parameters() if p.requires_grad),lora_parameters=sum(p.numel() for n,p in result.named_parameters() if '.lora_' in n))
    return result
qt.load_adapter=adapter_load
qt.load_qwen=load;qt.generate_qwen=predict;qt.QwenDataset.__getitem__=get
sys.argv=['foodlens.cli',*cli_args]
try:runpy.run_module('foodlens.cli',run_name='__main__')
finally:stream.close()
