"""Create an upload archive from allowlisted project files plus pristine upstream commit."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import zipfile


def main():
    p=argparse.ArgumentParser();p.add_argument("--project",type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument("--mamba",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();root=a.project.resolve()
    if a.output.exists():raise ValueError("Archive already exists; choose a new version name")
    upstream=json.loads((root/"configs/upstream_sources.json").read_text(encoding="utf-8"));commit=upstream["mamba"]["commit"]
    source_tar=subprocess.run(["git","-C",str(a.mamba),"archive","--format=tar",commit],capture_output=True,check=True).stdout
    selected=[]
    for name in ("README.md","run.py","pyproject.toml",".gitignore",".gitattributes"):
        selected.append(root/name)
    for name in ("src","scripts","tests","server","docs","configs","refine-logs","idea-stage","artifacts/data/dataset_v1","artifacts/data/inspection_full_20261204","artifacts/splits/v1","artifacts/protocol"):
        selected.extend(p for p in (root/name).rglob("*") if p.is_file())
    ignored={"model_starting_points.json","paths.local.example.json"}
    selected=[p for p in selected if "__pycache__" not in p.parts and p.suffix!=".pyc" and not p.name.endswith(".draft.json") and p.name not in ignored]
    a.output.parent.mkdir(parents=True,exist_ok=True);manifest={}
    with zipfile.ZipFile(a.output,"w",zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for path in sorted(set(selected)):
            name="performance-study/"+path.relative_to(root).as_posix();data=path.read_bytes()
            archive.writestr(name,data);manifest[name]=hashlib.sha256(data).hexdigest()
        with tarfile.open(fileobj=io.BytesIO(source_tar)) as upstream_tar:
            for member in upstream_tar:
                if not member.isfile():continue
                name="mamba/"+member.name;data=upstream_tar.extractfile(member).read()
                archive.writestr(name,data);manifest[name]=hashlib.sha256(data).hexdigest()
        archive.writestr("bundle_manifest.json",json.dumps({"purpose":"pretraining upload; no benchmark results","mamba_commit":commit,"files":manifest},ensure_ascii=False,indent=2)+"\n")
    digest=hashlib.sha256(a.output.read_bytes()).hexdigest()
    a.output.with_suffix(a.output.suffix+".sha256").write_text(digest+"  "+a.output.name+"\n",encoding="utf-8")
    print(json.dumps({"archive":str(a.output),"files":len(manifest),"bytes":a.output.stat().st_size,"sha256":digest},indent=2))


if __name__=="__main__":main()
