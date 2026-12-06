import copy
import unittest
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from chiller.io import read_json
from chiller.models.networks import PerformanceModel
from chiller.training.runner import train_neural,parameter_hash

PRE={"x_mean":[12.,25.,7.,10.,10.],"x_scale":[1.]*5,"y_mean":[50.,7.,31.2],"y_scale":[20.,.3,.4],"epsilon":3.,"s_Q":200.,"cp":4.186,"min_power":10.}
CONFIG=read_json(Path(__file__).resolve().parents[1]/"configs/train_development.json")


class ModelTests(unittest.TestCase):
    def test_static_and_lstm_shapes_and_gradients(self):
        torch.set_num_threads(1)
        x=torch.tensor(PRE["x_mean"],dtype=torch.float32).repeat(4,8,1)
        for mid in ("M04","M05","M06","A07"):
            model=PerformanceModel(mid,PRE,CONFIG)
            out=model(x)
            self.assertEqual(tuple(out["final"].shape),(4,3))
            out["final"].square().mean().backward()
            self.assertTrue(any(p.grad is not None and p.grad.abs().max()>0 for p in model.parameters()))

    def test_freeze_and_checkpoint_replay(self):
        torch.manual_seed(17)
        torch.set_num_threads(1)
        model=PerformanceModel("A07",PRE,CONFIG)
        x=torch.tensor(PRE["x_mean"],dtype=torch.float32).repeat(4,8,1)+torch.randn(4,8,5)*.05
        model.freeze_reference();before=parameter_hash(model.base)
        optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001)
        optimizer.zero_grad();model(x)["final"].square().mean().backward();optimizer.step()
        self.assertEqual(before,parameter_hash(model.base))
        import io
        buf=io.BytesIO();torch.save(model.state_dict(),buf);buf.seek(0)
        replay=PerformanceModel("A07",PRE,CONFIG);replay.load_state_dict(torch.load(buf,weights_only=True))
        self.assertTrue(torch.equal(model(x)["final"],replay(x)["final"]))

    def test_small_synthetic_supervised_fit(self):
        torch.manual_seed(17);torch.set_num_threads(1)
        rng=np.random.default_rng(17)
        x=rng.normal(0,.1,(12,1,5))+np.array(PRE["x_mean"])
        y=np.array(PRE["y_mean"])+np.stack([2*(x[:,0,0]-12),.1*(x[:,0,1]-25),.1*(x[:,0,0]-12)],1)
        meta=pd.DataFrame({"trial_id":["synthetic"]*12,"condition_id":["fixture"]*12})
        config={**CONFIG,"max_epochs":80,"patience":80,"learning_rate":.01,"batch_size":12}
        model=PerformanceModel("M04",PRE,config)
        logs=train_neural(model,x,y,x,y,meta,config,"cpu")
        self.assertLess(min(r["validation_score"] for r in logs),logs[0]["validation_score"]*.1)


if __name__=="__main__":unittest.main()
