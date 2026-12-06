"""Synthetic official-Mamba integration check; no RP-1043 model training."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from chiller.models.networks import PerformanceModel,HYBRIDS
from chiller.io import read_json,write_json
from chiller.training.runner import parameter_hash


def main():
    torch.manual_seed(17)
    config=read_json("configs/train_development.json")
    pre={"x_mean":[12.,25.,7.,10.,10.],"x_scale":[1.]*5,"y_mean":[50.,7.,31.2],"y_scale":[20.,.3,.4],"epsilon":3.,"s_Q":200.,"cp":4.186,"min_power":10.}
    checks={}
    for mid in ["M07","M08","M09","A01","A03","A05","A06","A08","A09"]:
        model=PerformanceModel(mid,pre,config).cuda()
        x=torch.tensor(pre["x_mean"],device="cuda").repeat(2,1 if mid=="A05" else 32,1)
        x=x+torch.randn_like(x)*.05
        before=None
        if mid in HYBRIDS:
            model.freeze_reference();before=parameter_hash(model.base)
        out=model(x)
        loss=(out["final"]-torch.tensor(pre["y_mean"],device="cuda")).square().mean()
        loss.backward()
        grads=[p.grad for p in model.parameters() if p.requires_grad]
        if not grads or any(g is None or not torch.isfinite(g).all() for g in grads) or not any(g.abs().max()>0 for g in grads):
            raise RuntimeError(f"Gradient check failed: {mid}")
        if before is not None and before!=parameter_hash(model.base):raise RuntimeError("Frozen reference changed")
        checks[mid]={"shape":list(out["final"].shape),"finite_gradients":True,"parameters":sum(p.numel() for p in model.parameters())}
    write_json("artifacts/protocol/neural_server_smoke.json",{"status":"PASS","purpose":"synthetic_implementation_check","models":checks})
    print("PASS: official Mamba model wrappers forward/backward; synthetic check only")


if __name__=="__main__":main()
