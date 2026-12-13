"""Make a named development config; no training and no edits to the base config."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from chiller.io import read_json,write_json
from chiller.training.runner import validate_training_config


def candidate(base,updates):
    result={k:v for k,v in base.items() if k!="selection"};result["status"]="DEVELOPMENT_CANDIDATE"
    for text in updates:
        key,separator,value=text.partition("=")
        if not separator or key not in result or key in {"status","scope","selection_metric"}:raise ValueError(f"Unknown/non-numeric option: {key}")
        decoded=json.loads(value)
        if isinstance(decoded,bool) or not isinstance(decoded,(int,float)):raise ValueError("Use a numeric value")
        result[key]=decoded
    validate_training_config(result)
    if result["window_length"] not in {16,32,64}:raise ValueError("Main configs use L=16/32/64; A05 supplies L=1 internally")
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument("--base",type=Path,default=Path("configs/train_development.json"));p.add_argument("--output",type=Path,required=True)
    p.add_argument("--set",nargs="*",default=[]);a=p.parse_args()
    if a.output.exists():raise ValueError("Candidate exists; use a new filename")
    write_json(a.output,candidate(read_json(a.base),a.set));print(a.output)


if __name__=="__main__":main()
