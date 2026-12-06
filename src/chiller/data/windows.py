from pathlib import Path
import numpy as np
import pandas as pd
from ..io import read_json, sha256
from .build import XCOLS, YCOLS


class WindowData:
    def __init__(self, dataset, split, fraction=1.0, subset_seed=101):
        self.dataset, self.split = Path(dataset), Path(split)
        self.config = read_json(self.dataset / "data_config.json")
        self.split_config = read_json(self.split / "split.json")
        if sha256(self.dataset / "rows.csv.gz") != self.split_config["rows_sha256"] or sha256(self.split / "windows.csv") != self.split_config["windows_sha256"]:
            raise ValueError("Dataset or window manifest differs from registered split")
        if sha256(self.dataset/"data_config.json")!=self.split_config["data_config_sha256"] or sha256(self.split/"train_subsets.json")!=self.split_config["train_subsets_sha256"]:
            raise ValueError("Data contract or registered training subsets changed")
        self.identity={"data_sha256":self.split_config["rows_sha256"],"windows_sha256":self.split_config["windows_sha256"],
                       "data_config_sha256":self.split_config["data_config_sha256"],"train_subsets_sha256":self.split_config["train_subsets_sha256"],
                       "split_config_sha256":sha256(self.split/"split.json")}
        self.rows = pd.read_csv(self.dataset / "rows.csv.gz", keep_default_na=False)
        self.windows = pd.read_csv(self.split / "windows.csv")
        if fraction not in (.25,.5,1.0):
            raise ValueError("Registered fractions: 0.25, 0.5, 1.0")
        if fraction < 1:
            subsets = read_json(self.split / "train_subsets.json")
            keep = subsets[str(subset_seed)][str(fraction)]
            self.windows = self.windows[(self.windows.role!="T") | self.windows.condition_id.isin(keep)].copy()
        self.x = self.rows[XCOLS].to_numpy(np.float64)
        self.y = self.rows[YCOLS].to_numpy(np.float64)
        self.fraction, self.subset_seed = fraction, subset_seed

    def arrays(self, role, length, shuffle_history=False, shuffle_seed=17):
        if length < 1 or length > self.split_config["max_window"]:
            raise ValueError("Window length outside registered range")
        records = self.windows[self.windows.role==role].reset_index(drop=True)
        if records.empty:
            raise ValueError(f"No windows for {role}")
        ids = records.target_index.to_numpy(int)
        x = np.stack([self.x[i-length+1:i+1].copy() for i in ids])
        if shuffle_history and length > 1:
            import hashlib
            for i,rowid in enumerate(records.target_row_id):
                seed = int.from_bytes(hashlib.sha256(f"{shuffle_seed}:{rowid}".encode()).digest()[:8], "little")
                x[i,:-1] = x[i,np.random.default_rng(seed).permutation(length-1)]
        return x, self.y[ids].copy(), records

    def fit_preprocessor(self, length):
        # Fit on unique source rows appearing in T input windows, not V/E or duplicated windows.
        training = self.windows[self.windows.role=="T"]
        ids = sorted({i for row in training.itertuples() for i in range(row.target_index-length+1, row.target_index+1)})
        x = self.x[ids]
        targets = self.y[training.target_index.to_numpy(int)]
        current = self.x[training.target_index.to_numpy(int)]
        cp = self.config["cp_kJ_kg_K"]
        qe = current[:,3] * cp * (current[:,0]-targets[:,1])
        qc = current[:,4] * cp * (targets[:,2]-current[:,1])
        return {"x_mean":x.mean(0).tolist(), "x_scale":np.maximum(x.std(0),1e-6).tolist(),
                "y_mean":targets.mean(0).tolist(), "y_scale":np.maximum(targets.std(0), self.config["output_scale_floor"]).tolist(),
                "epsilon":float(np.quantile(np.abs(qc-qe-targets[:,0]),.95)), "s_Q":float(max(np.median(qe),1.0)), "cp":cp,
                "min_power":self.config["min_power_kW"], "fit_role":"T", "training_targets":len(targets),
                "training_input_unique_rows":len(ids), "train_condition_count":training.condition_id.nunique()}
