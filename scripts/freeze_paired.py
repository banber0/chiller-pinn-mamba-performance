"""Fix decisive ablations to the V-selected full-system configuration, before E."""
import argparse
import copy
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from chiller.io import read_json,write_json


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--full-config",type=Path,required=True)
    a=p.parse_args();config=read_json(a.full_config)
    if config["status"]!="FROZEN" or config["selection"]["model_id"]!="M09":raise ValueError("Expected frozen M09 config")
    for model in ("A01","A03","A05","A06","A07","A08","A09"):
        output=a.full_config.parent/(model+".json")
        if output.exists():raise ValueError(f"Already exists: {output}")
    for model in ("A01","A03","A05","A06","A07","A08","A09"):
        ablation=copy.deepcopy(config)
        ablation["selection"].update({"model_id":model,"paired_to":"M09","criterion":"Fixed ablation of V-selected M09; no separate tuning","validation_score":None})
        write_json(a.full_config.parent/(model+".json"),ablation)
    print("Paired configs saved; M09 must finish first for each seed before reference-reusing ablations.")


if __name__=="__main__":main()
