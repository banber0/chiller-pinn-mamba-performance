"""Measure a saved model after training; no accuracy-based selection."""
import argparse
from pathlib import Path
import pickle
import sys
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from chiller.io import read_json,write_json,sha256,code_identity
from chiller.data.windows import WindowData
from chiller.models.networks import PerformanceModel
from chiller.training.runner import features


def main():
    p=argparse.ArgumentParser();p.add_argument("--run",type=Path,required=True);p.add_argument("--dataset",type=Path,required=True);p.add_argument("--split",type=Path,required=True)
    p.add_argument("--device",default="cuda");p.add_argument("--output",type=Path,required=True);p.add_argument("--warmup",type=int,default=10);p.add_argument("--repeats",type=int,default=50)
    a=p.parse_args();spec=read_json(a.run/"config.json");mid=spec["model_id"]
    if spec["source"]!=code_identity():raise ValueError("Checkpoint implementation differs from current source")
    data=WindowData(a.dataset,a.split,spec["fraction"],spec["subset_seed"])
    if any(spec[k]!=v for k,v in data.identity.items()):raise ValueError("Checkpoint/data mismatch")
    x,_,_=data.arrays("V",spec["window_length"],mid=="A06",spec["seed"])
    torch.set_num_threads(spec["config"]["cpu_threads"])
    classical=mid in {"M00","M01","M02","M03"}
    checkpoint=a.run/("checkpoint.pkl" if classical else "checkpoint.pt")
    if classical:
        with checkpoint.open("rb") as handle:model=pickle.load(handle)
    else:
        model=PerformanceModel(mid,spec["preprocessing"],spec["config"])
        model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True)["state_dict"]);model.to(a.device).eval()
    results={}
    for size in (1,128):
        batch=x[np.arange(size)%len(x)]
        if not classical:batch=torch.as_tensor(batch,dtype=torch.float32,device=a.device)
        def infer():
            if mid=="M00":return batch[:,-1,2]
            if classical:return model.predict(features(batch,mid=="M03"))
            return model(batch)["final"]
        def sync():
            if not classical and a.device.startswith("cuda"):torch.cuda.synchronize()
        times=[]
        with torch.no_grad():
            for _ in range(a.warmup):infer()
            sync()
            for _ in range(a.repeats):
                sync();start=time.perf_counter();infer();sync();times.append((time.perf_counter()-start)*1000)
        results[str(size)]={"median_ms":float(np.median(times)),"p95_ms":float(np.quantile(times,.95)),"samples_per_second":float(size/(np.median(times)/1000))}
    write_json(a.output,{"run":a.run.name,"model":mid,"checkpoint_sha256":sha256(checkpoint),"device":"cpu" if classical else a.device,"warmup":a.warmup,"repeats":a.repeats,"batches":results,"scope":"Includes model preprocessing and physical layer; excludes loading, input-window construction and host/device transfer; GPU synchronized."})


if __name__=="__main__":main()
