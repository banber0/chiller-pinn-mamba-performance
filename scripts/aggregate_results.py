"""Summarize an explicit campaign without dropping invalid/missing seeds."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from chiller.io import read_json,write_json

METRICS=["P_pred_RMSE","P_pred_MAE","TEO_pred_RMSE","TCO_pred_RMSE","COP_pred_RMSE","Qe_pred_RMSE"]


def summarize(frame):
    output=[]
    for key,group in frame.groupby(["model_id","split_id","fraction","subset_seed"],dropna=False):
        if group.seed.duplicated().any():raise ValueError("Repeated seed in same experiment; select one intended run")
        if group.identity.dropna().nunique()>1:raise ValueError("Different configuration/data identities in one comparison")
        row=dict(zip(["model_id","split_id","fraction","subset_seed"],key))
        row.update(n_expected=len(group),n_present=int((group.status=="EVALUATED").sum()))
        for metric in METRICS:
            values=pd.to_numeric(group[metric],errors="coerce");good=np.isfinite(values)
            row[metric+"_n_valid"]=int(good.sum())
            row[metric+"_mean"]=float(values.mean()) if good.all() else None
            row[metric+"_seed_std"]=float(values.std(ddof=1)) if good.all() and len(values)>1 else None
        output.append(row)
    return pd.DataFrame(output)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--runs",type=Path,default=Path("results/runs"))
    p.add_argument("--manifest",type=Path,required=True,help="Exact campaign; missing jobs remain visible")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--role",choices=["V","E"],default="E")
    a=p.parse_args();manifest=read_json(a.manifest);expected={};records=[]
    for job in manifest["jobs"]:
        argv=job["argv"]
        if "train" not in argv:continue
        get=lambda name:argv[argv.index(name)+1]
        run_id=get("--run-id");model=get("--model")
        if run_id in expected:raise ValueError("Duplicate training job")
        expected[run_id]={"run_id":run_id,"model_id":model,"split_id":Path(get("--split")).name,"seed":int(get("--seed")),"fraction":float(get("--fraction")),"subset_seed":int(get("--subset-seed"))}
    for run_id,base in expected.items():
        variants=[None]
        if a.role=="E":
            for job in manifest["jobs"]:
                argv=job["argv"]
                if "--run" in argv and Path(argv[argv.index("--run")+1]).name==run_id and "--variant" in argv:
                    variants.append(argv[argv.index("--variant")+1])
        for variant in variants:
            row=dict(base);row.update({m:None for m in METRICS});row.update(status="MISSING",identity=None)
            if variant:row["model_id"]=variant
            run=a.runs/run_id;folder=run/("evaluation_"+a.role+("_"+variant if variant else ""))
            if (run/"run_status.json").exists():row["status"]=read_json(run/"run_status.json")["status"]
            if (folder/"metrics.json").exists():
                spec=read_json(run/"config.json");metrics=read_json(folder/"metrics.json")
                if a.role=="E" and spec["phase"]!="formal":raise ValueError("Nonformal E artifact")
                row["identity"]=json.dumps({k:spec[k] for k in ("config","source","data_sha256","windows_sha256","data_config_sha256","train_subsets_sha256","split_config_sha256")},sort_keys=True)
                row["status"]="EVALUATED"
                row.update({m:metrics.get("macro",{}).get(m) for m in METRICS});row.update(metrics.get("physical",{}))
                if base["model_id"]=="M00":row.update(task="TEO_only",TEO_RMSE=metrics["RMSE"],TEO_MAE=metrics["MAE"])
            records.append(row)
    if not records:raise ValueError("No training jobs in manifest")
    frame=pd.DataFrame(records);summary=summarize(frame[frame.model_id!="M00"])
    a.output.mkdir(parents=True,exist_ok=False)
    frame.to_csv(a.output/"all_runs.csv",index=False);summary.to_csv(a.output/"summary_by_subset.csv",index=False)
    write_json(a.output/"summary.json",{"status":"DESCRIPTIVE_ONLY","manifest":str(a.manifest),"role":a.role,"expected_evaluations":len(frame),"present":int((frame.status=="EVALUATED").sum()),"note":"Invalid/missing seeds make full-domain means undefined. Subset sampling is separate from training seeds. Paired cluster inference is post-training work."})
    print(f"Reported {len(frame)} expected evaluations, including failures/missing runs")


if __name__=="__main__":main()
