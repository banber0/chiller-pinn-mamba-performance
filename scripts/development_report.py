"""List development V scores and failures for tuning; never reads test evaluations."""
import argparse
import csv
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from chiller.io import read_json,code_identity


def main():
    p=argparse.ArgumentParser();p.add_argument("--runs",type=Path,default=Path("results/runs"));p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise ValueError("Report exists; use a new name")
    records=[]
    for run in sorted(a.runs.iterdir()):
        if not (run/"config.json").is_file():continue
        s=read_json(run/"config.json")
        if s["phase"]!="development":continue
        status=read_json(run/"run_status.json") if (run/"run_status.json").exists() else {}
        m=read_json(run/"evaluation_V/metrics.json") if (run/"evaluation_V/metrics.json").exists() else {}
        runtime=read_json(run/"runtime.json") if (run/"runtime.json").exists() else {}
        row={"run_id":run.name,"model":s["model_id"],"split":s["split_id"],"status":status.get("status","UNKNOWN"),"current_code":s["source"]==code_identity(),"fraction":s["fraction"],"seed":s["seed"],"V_selection_score":m.get("validation_selection_score"),"V_P_RMSE":m.get("macro",{}).get("P_pred_RMSE"),"V_TEO_RMSE":m.get("macro",{}).get("TEO_pred_RMSE",m.get("RMSE")),"V_TCO_RMSE":m.get("macro",{}).get("TCO_pred_RMSE"),"V_COP_RMSE":m.get("macro",{}).get("COP_pred_RMSE"),"seconds":runtime.get("training_total_seconds"),"data_identity":s["data_sha256"],"split_identity":s["split_config_sha256"]}
        row.update({key:s["config"][key] for key in ("learning_rate","window_length","batch_size","max_epochs","lambda_energy","lambda_raw","lambda_bounds","xgb_n_estimators","xgb_max_depth","ridge_alpha")})
        records.append(row)
    if not records:raise ValueError("No development runs found")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    print(f"Wrote {len(records)} V-only records: {a.output}")


if __name__=="__main__":main()
