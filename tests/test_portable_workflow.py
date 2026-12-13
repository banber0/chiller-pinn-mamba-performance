import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from new_candidate import candidate


class PortableWorkflowTests(unittest.TestCase):
    def test_candidate_validation_does_not_mutate_base(self):
        root=Path(__file__).resolve().parents[1]
        base=json.loads((root/"configs/train_development.json").read_text())
        result=candidate(base,["learning_rate=0.0003","window_length=64"])
        self.assertEqual(result["learning_rate"],.0003);self.assertEqual(base["learning_rate"],.001)
        for changes in (["unknown=1"],["window_length=1"],["batch_size=0"],["xgb_subsample=2"],["lambda_raw=NaN"]):
            with self.assertRaises(ValueError):candidate(base,changes)

    def test_named_development_campaign_is_V_only(self):
        root=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp:
            work=Path(temp);(work/"candidate.json").write_text("{}")
            subprocess.run([sys.executable,str(root/"scripts/make_campaign.py"),"--phase","development","--models","M05","--config","candidate.json","--tag","c02","--neural-device","cpu","--output","jobs.json"],cwd=work,check=True,capture_output=True)
            jobs=json.loads((work/"jobs.json").read_text())["jobs"]
            self.assertEqual(len(jobs),1);self.assertTrue(jobs[0]["run_id"].startswith("c02_"))
            self.assertNotIn("predict",jobs[0]["argv"]);self.assertIn("candidate.json",jobs[0]["argv"])


if __name__=="__main__":unittest.main()
