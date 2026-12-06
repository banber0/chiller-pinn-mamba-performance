"""Small synthetic fixtures exercise the actual train/save/reload CLI code."""
import tempfile
import unittest
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from chiller.io import write_json,read_json,sha256
from chiller.data.build import XCOLS,YCOLS
from chiller.data.windows import WindowData
from chiller.training.runner import train_run,predict_run,freeze_config


def fixture(root):
    rng=np.random.default_rng(17)
    dataset=root/"data";split=root/"split";dataset.mkdir();split.mkdir()
    rows=[];windows=[]
    for part,role in enumerate(("T","V","E")):
        for i in range(12):
            x=np.array([12,25,7,10,10])+rng.normal(0,.05,5)
            y=np.array([50+2*(x[0]-12),7.,31.2])
            index=len(rows)
            rows.append({**dict(zip(XCOLS,x)),**dict(zip(YCOLS,y)),"trial_id":role,"condition_id":"C1","segment_id":role,"source_row_id":f"synthetic:{role}:{i}","time_s":i*10,"valid_running":True})
            if i>=3:windows.append({"target_index":index,"start_index":index-3,"trial_id":role,"condition_id":"C1","segment_id":role,"target_row_id":f"synthetic:{role}:{i}","role":role})
    pd.DataFrame(rows).to_csv(dataset/"rows.csv.gz",index=False,compression="gzip")
    pd.DataFrame(windows).to_csv(split/"windows.csv",index=False)
    write_json(dataset/"data_config.json",{"cp_kJ_kg_K":4.186,"min_power_kW":10.,"output_scale_floor":[1.,.05,.05],"max_window":4})
    write_json(split/"train_subsets.json",{str(seed):{"0.25":["C1"],"0.5":["C1"],"1.0":["C1"]} for seed in (101,202,303)})
    write_json(split/"split.json",{"split_id":"SYNTHETIC_ONLY","max_window":4,"rows_sha256":sha256(dataset/"rows.csv.gz"),"windows_sha256":sha256(split/"windows.csv"),"data_config_sha256":sha256(dataset/"data_config.json"),"train_subsets_sha256":sha256(split/"train_subsets.json")})
    config=read_json(Path(__file__).resolve().parents[1]/"configs/train_development.json")
    config.update({"max_epochs":2,"patience":2,"window_length":4,"cpu_threads":1})
    write_json(root/"config.json",config)
    return dataset,split,root/"config.json"


class EndToEndTests(unittest.TestCase):
    def test_xgboost_and_history_features(self):
        import importlib.util
        if importlib.util.find_spec("xgboost") is None:self.skipTest("xgboost is required in the server environment")
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);dataset,split,config=fixture(root)
            small=read_json(config);small["xgb_n_estimators"]=3;write_json(config,small)
            for model in ("M02","M03"):
                train_run(dataset,split,config,model,17,root/"runs",model,"cpu")
                self.assertEqual(read_json(root/"runs"/model/"run_status.json")["status"],"COMPLETE")

    def test_real_entrypoints_on_synthetic_data(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);dataset,split,config=fixture(root)
            for model in ("M01","M04","M05","M06","A07"):
                train_run(dataset,split,config,model,17,root/"runs",model,"cpu")
                run=root/"runs"/model
                self.assertEqual(read_json(run/"run_status.json")["status"],"COMPLETE")
                self.assertFalse((run/"evaluation_E").exists())
                with self.assertRaises(ValueError):predict_run(run,dataset,split,"E",device="cpu")
                replay=run/"replay_V"
                predict_run(run,dataset,split,"V",device="cpu",output=replay)
                original=pd.read_csv(run/"evaluation_V"/"predictions.csv.gz")
                restored=pd.read_csv(replay/"predictions.csv.gz")
                self.assertTrue(np.allclose(original[["P_pred","TEO_pred","TCO_pred"]],restored[["P_pred","TEO_pred","TCO_pred"]]))
            freeze_config(root/"runs"/"M05",root/"frozen.json")
            self.assertEqual(read_json(root/"frozen.json")["status"],"FROZEN")
            tampered=read_json(root/"frozen.json");tampered["learning_rate"]*=2
            write_json(root/"tampered.json",tampered)
            with self.assertRaises(ValueError):train_run(dataset,split,root/"tampered.json","M05",17,root/"runs","invalid_frozen","cpu",phase="formal")
            train_run(dataset,split,root/"frozen.json","M05",17,root/"runs","formal_M05","cpu",phase="formal")
            predict_run(root/"runs"/"formal_M05",dataset,split,"E",device="cpu")
            from unittest.mock import patch
            with patch("chiller.training.runner.code_identity",return_value={"source_sha256":"changed"}):
                with self.assertRaises(ValueError):predict_run(root/"runs"/"formal_M05",dataset,split,"V",device="cpu",output=root/"changed_source")
            predict_run(root/"runs"/"A07",dataset,split,"V",device="cpu",variant="A04")
            train_run(dataset,split,config,"A07",17,root/"runs","paired_A07","cpu",reference_run=root/"runs"/"A07")
            a=read_json(root/"runs"/"A07"/"runtime.json")
            b=read_json(root/"runs"/"paired_A07"/"runtime.json")
            self.assertEqual(a["reference_hash_before_and_after"],b["reference_hash_before_and_after"])

    def test_future_rows_and_shuffling(self):
        with tempfile.TemporaryDirectory() as temp:
            dataset,split,_=fixture(Path(temp))
            data=WindowData(dataset,split)
            x,y,m=data.arrays("T",4)
            target=int(m.iloc[0].target_index)
            data.x[target+1:]+=9999
            new,_,_=data.arrays("T",4)
            self.assertTrue(np.array_equal(new[0],x[0]))
            a,_,_=data.arrays("T",4,True,17)
            b,_,_=data.arrays("T",4,True,17)
            self.assertTrue(np.array_equal(a,b))
            self.assertTrue(np.array_equal(a[:,-1],new[:,-1]))
            self.assertTrue(np.array_equal(np.sort(a[:,:-1],axis=1),np.sort(new[:,:-1],axis=1)))

    def test_modified_data_contract_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            dataset,split,_=fixture(Path(temp))
            conf=read_json(dataset/"data_config.json");conf["cp_kJ_kg_K"]=42
            write_json(dataset/"data_config.json",conf)
            with self.assertRaises(ValueError):WindowData(dataset,split)


if __name__=="__main__":unittest.main()
