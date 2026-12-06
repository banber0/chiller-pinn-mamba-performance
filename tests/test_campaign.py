import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class CampaignTests(unittest.TestCase):
    def test_paired_dependencies_and_inference_variants(self):
        script=Path(__file__).resolve().parents[1]/"scripts/make_campaign.py"
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);folder=root/"configs/frozen/S1_1";folder.mkdir(parents=True)
            for name in ("M09","A01","A05","A06","A07"):(folder/(name+".json")).write_text("{}")
            subprocess.run([sys.executable,str(script),"--phase","formal","--models","A01","M09","A05","A06","A07","--output","campaign.json"],cwd=root,check=True,capture_output=True)
            jobs=json.loads((root/"campaign.json").read_text())["jobs"]
            completed=set()
            for job in jobs:
                argv=job["argv"]
                if "--reference-run" in argv:self.assertIn(Path(argv[argv.index("--reference-run")+1]).name,completed)
                if "train" in argv:completed.add(job["run_id"])
            variants=[job["argv"][job["argv"].index("--variant")+1] for job in jobs if "--variant" in job["argv"]]
            self.assertEqual(variants.count("A02"),3);self.assertEqual(variants.count("A04"),3)


if __name__=="__main__":unittest.main()
