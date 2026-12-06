import unittest
from pathlib import Path
import sys
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from aggregate_results import summarize,METRICS


class AggregationTests(unittest.TestCase):
    def records(self):
        return pd.DataFrame([dict(model_id="M09",split_id="S1_1",fraction=1.,subset_seed=101,seed=seed,status="EVALUATED",identity="same",**{m:1. for m in METRICS}) for seed in (17,42,2026)])

    def test_invalid_seed_does_not_disappear(self):
        frame=self.records();frame.loc[0,"COP_pred_RMSE"]=None
        result=summarize(frame).iloc[0]
        self.assertEqual(result.COP_pred_RMSE_n_valid,2)
        self.assertTrue(pd.isna(result.COP_pred_RMSE_mean))
        self.assertEqual(result.n_expected,3)

    def test_duplicate_seed_or_mixed_identity_rejected(self):
        frame=self.records();frame.loc[0,"seed"]=42
        with self.assertRaises(ValueError):summarize(frame)
        frame=self.records();frame.loc[0,"identity"]="different"
        with self.assertRaises(ValueError):summarize(frame)


if __name__=="__main__":unittest.main()
