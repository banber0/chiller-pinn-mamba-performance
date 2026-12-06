"""Read-only checks on the prepared real dataset; no parameter optimization."""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from chiller.data.windows import WindowData
from chiller.data.splits import validate_windows
from chiller.io import read_json,write_json
from chiller.physics.thermodynamics import project_numpy,derived


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--dataset",type=Path,required=True)
    parser.add_argument("--splits",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if sys.flags.optimize:raise RuntimeError("Run without -O: verification assertions must be enabled")
    expected={"S1_1","S1_2","S1_3","S2_I","S2_E"}
    found={p.name for p in args.splits.iterdir() if p.is_dir() and (p/"split.json").is_file()}
    if found!=expected:raise ValueError(f"Expected five registered splits; found {sorted(found)}")
    results={}
    for folder in sorted(p for p in args.splits.iterdir() if p.is_dir() and (p/"split.json").is_file()):
        data=WindowData(args.dataset,folder)
        isolation=validate_windows(data.rows,data.windows,data.config["max_window"])
        pre=data.fit_preprocessor(32)
        assert all(s>0 for s in pre["y_scale"])
        checks={}
        target_sets=[]
        for length in (1,16,32,64):
            x,y,meta=data.arrays("T",length)
            target_sets.append(set(meta.target_row_id))
            assert x.shape==(len(y),length,5)
        assert all(s==target_sets[0] for s in target_sets)
        x,y,meta=data.arrays("T",32)
        scaled=(x-np.array(pre["x_mean"]))/pre["x_scale"]
        assert np.allclose(scaled*pre["x_scale"]+pre["x_mean"],x)
        fixed=project_numpy(x[:,-1],y,pre["y_scale"],pre["epsilon"],pre["cp"])
        assert np.max(np.abs(derived(x[:,-1],fixed,pre["cp"])["rE"]))<=pre["epsilon"]+1e-8
        original=pre.copy()
        held=sorted({i for row in data.windows[data.windows.role!="T"].itertuples() for i in range(row.target_index-data.config["max_window"]+1,row.target_index+1)})
        data.y[held]=1e9;data.x[held]=1e9
        assert data.fit_preprocessor(32)==original
        budgets={}
        for subset_seed in (101,202,303):
            previous=set()
            for fraction in (.25,.5,1.):
                reduced=WindowData(args.dataset,folder,fraction,subset_seed)
                training=set(reduced.windows.loc[reduced.windows.role=="T","condition_id"])
                assert previous.issubset(training);previous=training
                for role in ("V","E"):
                    assert set(reduced.windows.loc[reduced.windows.role==role,"target_row_id"])==set(data.windows.loc[data.windows.role==role,"target_row_id"])
                budgets[f"{subset_seed}:{fraction}"]={"conditions":len(training),"targets":int((reduced.windows.role=="T").sum())}
        results[folder.name]={"source_counts":isolation,"common_targets_all_lengths":True,"heldout_perturbation_does_not_change_preprocessing":True,"budgets":budgets}
    write_json(args.output,{"status":"PASS","type":"pretraining_data_checks","splits":results})
    print(f"PASS: {len(results)} splits; source isolation, window shapes, train-only preprocessing, nested budgets")


if __name__=="__main__":main()
