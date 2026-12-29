"""Run a single CUDA module, keeping arguments and synchronized timings."""
import json
import runpy
import sys
import time
import torch

module = sys.argv.pop(1)
start = time.perf_counter()
torch.cuda.reset_peak_memory_stats()
runpy.run_module(module, run_name="__main__")
torch.cuda.synchronize()
print("PROFILE",json.dumps(dict(module=module, elapsed=time.perf_counter()-start,
     peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())))
