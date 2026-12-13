"""Create a portable return archive with results, environment, code and prepared data."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def main():
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    if a.output.exists():raise ValueError("Archive exists")
    selected=[root/name for name in ("run.py","README.md","pyproject.toml")]
    for folder in ("src","scripts","server","configs","docs","results","artifacts","refine-logs","idea-stage"):
        selected.extend(path for path in (root/folder).rglob("*") if path.is_file() and "__pycache__" not in path.parts and path.suffix!=".pyc")
    if a.output.resolve() in [p.resolve() for p in selected]:raise ValueError("Output must be outside the archived directories; use exports/")
    a.output.parent.mkdir(parents=True,exist_ok=True);manifest={}
    with zipfile.ZipFile(a.output,"w",zipfile.ZIP_DEFLATED,allowZip64=True) as archive:
        for path in sorted(set(selected)):
            name="performance-study/"+path.relative_to(root).as_posix();data=path.read_bytes()
            archive.writestr(name,data);manifest[name]=hashlib.sha256(data).hexdigest()
        archive.writestr("return_manifest.json",json.dumps(manifest,indent=2))
    digest=hashlib.sha256(a.output.read_bytes()).hexdigest()
    a.output.with_suffix(a.output.suffix+".sha256").write_text(digest+"  "+a.output.name+"\n",encoding="utf-8")
    print(f"Saved {len(manifest)} files to {a.output}")


if __name__=="__main__":main()
