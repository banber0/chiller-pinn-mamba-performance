"""Freeze best completed development configs using registered V scores, never E."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from chiller.io import read_json,code_identity
from chiller.data.windows import WindowData
from chiller.training.runner import freeze_config


def main():
    p=argparse.ArgumentParser();p.add_argument("--runs",type=Path,default=Path("results/runs"));p.add_argument("--split",required=True)
    p.add_argument("--models",nargs="+",required=True);p.add_argument("--output-root",type=Path,default=Path("configs/frozen"))
    a=p.parse_args()
    current=WindowData("artifacts/data/dataset_v1",Path("artifacts/splits/v1")/a.split)
    for model in a.models:
        candidates=[]
        for run in a.runs.iterdir():
            if not (run/"run_status.json").is_file():continue
            if read_json(run/"run_status.json")["status"]!="COMPLETE":continue
            spec=read_json(run/"config.json")
            if spec["source"]!=code_identity() or any(spec.get(k)!=v for k,v in current.identity.items()):continue
            if spec["phase"]!="development" or spec["model_id"]!=model or spec["split_id"]!=a.split or spec["fraction"]!=1.:continue
            metric=read_json(run/"evaluation_V/metrics.json")
            score=metric.get("validation_selection_score") if model!="M00" else metric["RMSE"]
            if score is not None:candidates.append((score,run))
        if not candidates:raise ValueError(f"No completed finite V candidate: {a.split}/{model}")
        candidates.sort(key=lambda item:(item[0],item[1].name))
        winner=candidates[0][1]
        print(freeze_config(winner,a.output_root/a.split/(model+".json")))


if __name__=="__main__":main()
