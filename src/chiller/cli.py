import argparse
import json
from pathlib import Path

from .data.inspect import inspect_data
from .environment import describe_environment, mamba_witness


def main(argv=None):
    parser = argparse.ArgumentParser(description="RP-1043 performance study tools")
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor", help="Record environment; does not install anything")
    doctor.add_argument("--output", type=Path)
    inspect = commands.add_parser("inspect-data", help="Inventory and optionally inspect candidate workbooks")
    inspect.add_argument("--data-root", type=Path, required=True)
    inspect.add_argument("--output", type=Path, required=True, help="New inspection directory")
    inspect.add_argument("--inventory-only", action="store_true", help="Hash files without Excel readers")
    smoke = commands.add_parser("smoke-mamba", help="Synthetic CUDA forward/backward check, not training")
    smoke.add_argument("--output", type=Path, required=True)
    build = commands.add_parser("build-dataset", help="Build SI rows with original provenance and eligibility")
    build.add_argument("--data-root", type=Path, required=True)
    build.add_argument("--config", type=Path, required=True)
    build.add_argument("--output", type=Path, required=True)
    splits = commands.add_parser("make-splits", help="Create grouped splits and common target windows")
    splits.add_argument("--dataset", type=Path, required=True)
    splits.add_argument("--output", type=Path, required=True)
    train = commands.add_parser("train", help="Train one registered model; evaluate V only")
    train.add_argument("--dataset", type=Path, required=True)
    train.add_argument("--split", type=Path, required=True)
    train.add_argument("--config", type=Path, required=True)
    train.add_argument("--model", required=True)
    train.add_argument("--seed", type=int, default=17)
    train.add_argument("--run-root", type=Path, default=Path("results/runs"))
    train.add_argument("--run-id", required=True)
    train.add_argument("--device", default="cuda")
    train.add_argument("--fraction", type=float, default=1.)
    train.add_argument("--subset-seed", type=int, default=101)
    train.add_argument("--phase", choices=["development","formal"], default="development")
    train.add_argument("--reference-run",type=Path,help="Matching M09 run whose frozen PINN reference is reused by paired ablations")
    predict=commands.add_parser("predict", help="Reload a checkpoint and evaluate a named partition")
    predict.add_argument("--run",type=Path,required=True)
    predict.add_argument("--dataset",type=Path,required=True)
    predict.add_argument("--split",type=Path,required=True)
    predict.add_argument("--role",choices=["T","V","E"],required=True)
    predict.add_argument("--device",default="cuda")
    predict.add_argument("--variant",choices=["A02","A04"])
    predict.add_argument("--output",type=Path)
    freeze=commands.add_parser("freeze-config",help="Freeze a V-selected completed development configuration")
    freeze.add_argument("--run",type=Path,required=True)
    freeze.add_argument("--output",type=Path,required=True)
    args = parser.parse_args(argv)
    try:
        if args.command=="train":
            from .training.runner import train_run
            print(json.dumps(train_run(args.dataset,args.split,args.config,args.model,args.seed,args.run_root,args.run_id,args.device,args.fraction,args.subset_seed,args.phase,args.reference_run),ensure_ascii=False,indent=2)); return 0
        if args.command=="predict":
            from .training.runner import predict_run
            print(json.dumps(predict_run(args.run,args.dataset,args.split,args.role,args.device,args.variant,args.output),ensure_ascii=False,indent=2)); return 0
        if args.command=="freeze-config":
            from .training.runner import freeze_config
            print(json.dumps(freeze_config(args.run,args.output),ensure_ascii=False,indent=2)); return 0
        if args.command == "build-dataset":
            from .data.build import build_dataset
            print(json.dumps(build_dataset(args.data_root, args.config, args.output), ensure_ascii=False, indent=2))
            return 0
        if args.command == "make-splits":
            from .data.splits import make_splits
            print(json.dumps(make_splits(args.dataset, args.output), ensure_ascii=False, indent=2))
            return 0
        if args.command == "inspect-data":
            report = inspect_data(args.data_root, args.output, args.inventory_only)
            print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
            return 2 if report["summary"]["status"] == "INSPECTION_INCOMPLETE" else 0
        result = describe_environment() if args.command == "doctor" else mamba_witness()
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 2 if result.get("status") == "FAIL" else 0
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 2
