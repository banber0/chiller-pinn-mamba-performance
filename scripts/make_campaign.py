"""Generate runnable command manifests. Does not launch training or inspect E scores."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from chiller.io import write_json


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--phase",choices=["development","formal","limited"],required=True)
    p.add_argument("--splits",nargs="+",default=["S1_1"])
    p.add_argument("--models",nargs="+",default=["M01","M02","M03","M04","M05","M06","M07","M08","M09"])
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError("Campaign exists")
    jobs=[]
    for split in a.splits:
        for model in sorted(a.models,key=lambda m:m in {"A01","A05","A06","A07","A09"}):
            if model in {"A02","A04"}:
                raise ValueError("A02/A04 are predict variants of A01/M05; see SERVER_TRAINING.md")
            config="configs/train_development.json" if a.phase=="development" else f"configs/frozen/{split}/{model}.json"
            if a.phase!="development" and not Path(config).is_file():
                raise ValueError(f"Select and freeze using V before generating formal jobs: {config}")
            seeds=[17] if a.phase=="development" or model in {"M00","M01"} else [17,42,2026]
            fractions=[.25,.5] if a.phase=="limited" else [1.]
            subsets=[101,202,303] if a.phase=="limited" else [101]
            for seed in seeds:
                for fraction in fractions:
                    for subset in subsets:
                        run_id=f"{a.phase}_{split}_{model}_s{seed}_f{fraction}_u{subset}"
                        command=["run.py","train","--dataset","artifacts/data/dataset_v1","--split",f"artifacts/splits/v1/{split}","--config",config,"--model",model,"--seed",str(seed),"--run-id",run_id,"--phase","development" if a.phase=="development" else "formal","--fraction",str(fraction),"--subset-seed",str(subset),"--device","cpu" if model in {"M00","M01","M02","M03"} else "cuda"]
                        if a.phase!="development" and model in {"A01","A05","A06","A07","A09"}:
                            reference=f"{a.phase}_{split}_M09_s{seed}_f{fraction}_u{subset}"
                            if "M09" not in a.models and not Path(f"results/runs/{reference}/reference.pt").is_file():
                                raise ValueError(f"Complete matching M09 first: {reference}")
                            command.extend(["--reference-run",f"results/runs/{reference}"])
                        jobs.append({"run_id":run_id,"argv":command,"stage":"train_V_only"})
                        if a.phase!="development":
                            jobs.append({"run_id":run_id+"_E","argv":["run.py","predict","--run",f"results/runs/{run_id}","--dataset","artifacts/data/dataset_v1","--split",f"artifacts/splits/v1/{split}","--role","E","--device","cpu" if model in {"M00","M01","M02","M03"} else "cuda"],"stage":"evaluate_frozen_E"})
                            if model in {"M09","A01"}:
                                variant="A04" if model=="M09" else "A02"
                                command=jobs[-1]["argv"]+["--variant",variant]
                                jobs.append({"run_id":run_id+"_E_"+variant,"argv":command,"stage":"evaluate_frozen_E"})
    write_json(a.output,{"phase":a.phase,"jobs":jobs,"note":"Commands are sequential; ordinary training runs never evaluate E"})
    print(f"Wrote {len(jobs)} commands to {a.output}")


if __name__=="__main__":main()
