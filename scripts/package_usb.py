"""Package local research data and reproducible project sources for a private USB transfer."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import zipfile
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from chiller.io import read_json,write_json,sha256


def main():
    p=argparse.ArgumentParser();p.add_argument("--project",type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument("--mamba-repo",type=Path,required=True)
    p.add_argument("--raw-root",type=Path,required=True);p.add_argument("--reports-root",type=Path);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();root=a.project.resolve()
    if a.output.exists():raise ValueError("Archive exists; choose a new release filename")
    upstream=read_json(root/"configs/upstream_sources.json")
    raw_files=sorted(p for p in a.raw_root.rglob("*") if p.is_file())
    raw_manifest=[{"path":p.relative_to(a.raw_root).as_posix(),"bytes":p.stat().st_size,"sha256":sha256(p)} for p in raw_files]
    raw_lookup={r["path"]:r["sha256"] for r in raw_manifest}
    for trial in read_json(root/"artifacts/data/dataset_v1/build_report.json")["trials"]:
        if raw_lookup.get(trial["file"])!=trial["file_sha256"]:raise ValueError("Included raw trial differs from prepared data")
    write_json(root/"artifacts/protocol/usb_raw_manifest.json",{"local_directory_file_count":len(raw_files),"total_bytes":sum(r["bytes"] for r in raw_manifest),"scope":"Every file in the user's local Chiller Data directory. Training cohort remains normal/normal1/normal2.","files":raw_manifest})
    selected=[root/name for name in ("README.md","run.py","pyproject.toml",".gitignore",".gitattributes")]
    folders=("src","scripts","tests","server","docs","configs","refine-logs","idea-stage","artifacts/data/dataset_v1","artifacts/data/inspection_full_20261204","artifacts/splits/v1","artifacts/protocol")
    for folder in folders:selected.extend(path for path in (root/folder).rglob("*") if path.is_file())
    selected=[p for p in selected if "__pycache__" not in p.parts and p.suffix!=".pyc" and not p.name.endswith(".draft.json") and p.name not in {"model_starting_points.json","paths.local.example.json"}]
    a.output.parent.mkdir(parents=True,exist_ok=True);manifest={}
    with zipfile.ZipFile(a.output,"w",zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as archive:
        def add(name,data):
            archive.writestr(name,data);manifest[name]=hashlib.sha256(data).hexdigest()
        for path in sorted(set(selected)):add("performance-study/"+path.relative_to(root).as_posix(),path.read_bytes())
        for path in raw_files:add("raw_data/ChillerData/"+path.relative_to(a.raw_root).as_posix(),path.read_bytes())
        if a.reports_root:
            for name in ("1043-RP FDD Data.pdf","1043-RP FDD Tools.pdf"):
                add("source_reports/"+name,(a.reports_root/name).read_bytes())
        for key,folder in (("mamba","mamba"),("mamba_compat","mamba_compat")):
            source=subprocess.run(["git","-C",str(a.mamba_repo),"archive","--format=tar",upstream[key]["commit"]],capture_output=True,check=True).stdout
            with tarfile.open(fileobj=io.BytesIO(source)) as tar:
                for member in tar:
                    if member.isfile():add(folder+"/"+member.name,tar.extractfile(member).read())
        add("START_HERE.md",(root/"docs/USB_START_HERE.md").read_bytes())
        archive.writestr("bundle_manifest.json",json.dumps({"release":"usb-20261207","mamba_commit":upstream["mamba"]["commit"],"mamba_compat_commit":upstream["mamba_compat"]["commit"],"raw_file_count":len(raw_files),"files":manifest},ensure_ascii=False,indent=2)+"\n")
    digest=sha256(a.output)
    a.output.with_suffix(a.output.suffix+".sha256").write_text(digest+"  "+a.output.name+"\n",encoding="utf-8")
    print(json.dumps({"archive":str(a.output),"bytes":a.output.stat().st_size,"files":len(manifest),"raw_files":len(raw_files),"sha256":digest},indent=2))


if __name__=="__main__":main()
