"""Run a reviewed manifest sequentially; logs and exit codes persist. No shell interpolation."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("manifest",type=Path)
    parser.add_argument("--dry-run",action="store_true")
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    manifest=json.loads(args.manifest.read_text(encoding="utf-8"))
    jobs=manifest["jobs"]
    if args.dry_run:
        for job in jobs:print(json.dumps([sys.executable]+job["argv"],ensure_ascii=False))
        print(f"DRY_RUN: {len(jobs)} commands; no training launched")
        return
    progress=args.manifest.with_suffix(".progress.json")
    state=json.loads(progress.read_text(encoding="utf-8")) if progress.exists() else {}
    logs=root/"results"/"campaign_logs";logs.mkdir(parents=True,exist_ok=True)
    for job in jobs:
        name=job["run_id"]
        if state.get(name,{}).get("status")=="COMPLETE":continue
        if name in state:
            raise RuntimeError(f"Prior failed/interrupted job {name}; inspect log and use a new run_id after correction")
        logfile=logs/(name+".log")
        state[name]={"status":"RUNNING","log":str(logfile)}
        progress.write_text(json.dumps(state,indent=2),encoding="utf-8")
        try:
            with logfile.open("w",encoding="utf-8") as handle:
                result=subprocess.run([sys.executable,"-u"]+job["argv"],cwd=root,stdout=handle,stderr=subprocess.STDOUT)
            state[name]["exit_code"]=result.returncode
            state[name]["status"]="COMPLETE" if result.returncode==0 else "FAILED"
        except BaseException as exc:
            state[name]["status"]="INTERRUPTED";state[name]["error"]=str(exc)
            progress.write_text(json.dumps(state,indent=2),encoding="utf-8")
            raise
        progress.write_text(json.dumps(state,indent=2),encoding="utf-8")
        print(name,state[name]["status"],flush=True)
        if result.returncode:raise SystemExit(result.returncode)


if __name__=="__main__":main()
