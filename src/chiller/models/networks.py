import torch
from torch import nn
from ..physics.torch_ops import project

MODEL_IDS = [f"M{i:02d}" for i in range(10)] + [f"A{i:02d}" for i in range(1,10)]
HYBRIDS = {"M09","A01","A05","A06","A07","A08","A09"}
PROJECTED = {"M09","A03","A04","A05","A06","A07","A09"}


class MLP(nn.Module):
    def __init__(self,width=32):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(5,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh(),nn.Linear(width,3))

    def forward(self,x):
        return self.layers(x)


class Temporal(nn.Module):
    def __init__(self,kind,width=32,lstm_width=32,d_state=16,d_conv=4,expand=2):
        super().__init__()
        self.kind=kind
        if kind=="lstm":
            self.embedding=nn.Identity()
            self.core=nn.LSTM(5,lstm_width,batch_first=True)
            self.head=nn.Linear(lstm_width,3)
        else:
            from mamba_ssm import Mamba
            self.embedding=nn.Linear(5,width)
            self.core=Mamba(d_model=width,d_state=d_state,d_conv=d_conv,expand=expand)
            self.head=nn.Linear(width,3)

    def forward(self,x):
        h=self.core(self.embedding(x))
        if self.kind=="lstm":
            h=h[0]
        return self.head(h[:,-1])


class PerformanceModel(nn.Module):
    def __init__(self,model_id,pre,config):
        super().__init__()
        if model_id not in MODEL_IDS or model_id in {"M00","M01","M02","M03","A02"}:
            raise ValueError(f"Unsupported neural training model: {model_id}")
        self.model_id,self.pre,self.config=model_id,pre,config
        for name in ("x_mean","x_scale","y_mean","y_scale"):
            self.register_buffer(name,torch.tensor(pre[name],dtype=torch.float32))
        self.base=MLP(config["width"]) if model_id in HYBRIDS | {"M04","M05","A04"} else None
        self.temporal=None
        if model_id not in {"M04","M05","A04"}:
            kind="lstm" if model_id in {"M06","A07"} else "mamba"
            state=config["a03_d_state"] if model_id=="A03" else config["d_state"]
            self.temporal=Temporal(kind,config["width"],config["lstm_width"],state,config["d_conv"],config["expand"])

    def reference(self,x):
        return self.y_mean+self.y_scale*self.base((x[:,-1]-self.x_mean)/self.x_scale)

    def freeze_reference(self):
        if self.base is None:
            raise ValueError("No reference network")
        self.base.requires_grad_(False)
        self.base.eval()

    def forward(self,x,reference_only=False):
        if reference_only:
            z=self.reference(x)
            return {"base":z,"raw":z,"final":z}
        base=self.reference(x) if self.base is not None else None
        if self.temporal is not None:
            delta=self.temporal((x-self.x_mean)/self.x_scale)
            raw=(base if base is not None else self.y_mean)+self.y_scale*delta
        else:
            raw=base
        final=project(x[:,-1],raw,self.y_scale,self.pre["epsilon"],self.pre["cp"]) if self.model_id in PROJECTED else raw
        return {"base":base,"raw":raw,"final":final}
