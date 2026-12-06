"""Read-only integrity check of the extracted upload bundle."""
import hashlib
import json
from pathlib import Path
import sys


def main():
    root=Path(sys.argv[1] if len(sys.argv)>1 else "..").resolve()
    manifest=json.loads((root/"bundle_manifest.json").read_text(encoding="utf-8"))
    for name,expected in manifest["files"].items():
        path=(root/name).resolve()
        if not path.is_relative_to(root):raise ValueError("Invalid bundle member path")
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:raise ValueError(f"Missing/changed: {name}")
    print(f"PASS: {len(manifest['files'])} extracted files; Mamba commit {manifest['mamba_commit']}")


if __name__=="__main__":main()
