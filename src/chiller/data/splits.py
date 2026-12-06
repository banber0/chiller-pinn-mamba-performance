from pathlib import Path
import math
import numpy as np
import pandas as pd

from ..io import read_json, write_json, sha256
from .build import XCOLS, YCOLS


def candidate_windows(rows, max_window):
    records = []
    for target, row in rows[rows.eligible_target].iterrows():
        start = target - max_window + 1
        if start < 0:
            continue
        window = rows.loc[start:target]
        if len(window) != max_window or not window.valid_running.all():
            continue
        if window.trial_id.nunique() != 1 or window.segment_id.nunique() != 1 or window.condition_id.nunique() != 1:
            continue
        if (window.condition_id == "").any():
            continue
        records.append({"target_index": int(target), "start_index": int(start),
                        "trial_id": row.trial_id, "condition_id": row.condition_id,
                        "segment_id": row.segment_id, "target_row_id": row.source_row_id})
    return pd.DataFrame(records)


def validate_windows(rows, windows, max_window):
    source_sets = {role: set() for role in ("T", "V", "E")}
    for record in windows.itertuples():
        window = rows.iloc[record.start_index:record.target_index + 1]
        if len(window) != max_window or not window.valid_running.all() or window.segment_id.nunique() != 1 or window.condition_id.nunique() != 1 or window.trial_id.nunique() != 1:
            raise ValueError("Invalid window continuity")
        if window.iloc[-1].source_row_id != record.target_row_id:
            raise ValueError("Target provenance mismatch")
        source_sets[record.role].update(window.source_row_id)
    for a,b in [("T","V"),("T","E"),("V","E")]:
        if source_sets[a] & source_sets[b]:
            raise ValueError(f"Source leakage between {a} and {b}")
    if any(not source_sets[role] for role in source_sets):
        raise ValueError("Empty T/V/E")
    return {role: len(ids) for role, ids in source_sets.items()}


def make_splits(dataset, output):
    dataset, output = Path(dataset), Path(output)
    config = read_json(dataset / "data_config.json")
    rows = pd.read_csv(dataset / "rows.csv.gz", keep_default_na=False)
    reference = pd.read_csv(dataset / "reference_intervals.csv").drop_duplicates("condition_id").set_index("condition_id")
    windows = candidate_windows(rows, config["max_window"])
    if windows.empty:
        raise ValueError("No eligible windows")
    output.mkdir(parents=True, exist_ok=False)
    trials = config["included_trials"]
    definitions = []
    for i in range(3):
        definitions.append((f"S1_{i+1}", "trial_id", {trials[i]: "T", trials[(i+1)%3]: "V", trials[(i+2)%3]: "E"}))
    conditions = sorted(windows.condition_id.unique())
    nominal = reference.loc[conditions, ["nominal_TEO_F", "nominal_TCI_F", "nominal_load_rank"]]
    rng = np.random.default_rng(config["split_seed"])
    for _ in range(10000):
        order = rng.permutation(conditions).tolist()
        nt = math.ceil(len(order) * .6)
        nv = (len(order) - nt) // 2
        train = nominal.loc[order[:nt]]
        held = nominal.loc[order[nt:]]
        if ((held >= train.min()) & (held <= train.max())).all().all():
            break
    else:
        raise ValueError("Could not construct range-supported nominal combination split")
    definitions.append(("S2_I", "condition_id", {c: "T" if i < nt else "V" if i < nt+nv else "E" for i,c in enumerate(order)}))
    boundary = [c for c in conditions if reference.loc[c, "nominal_TCI_F"] == 85]
    rest = rng.permutation([c for c in conditions if c not in boundary]).tolist()
    val_count = max(1, round(len(rest) * .2))
    definitions.append(("S2_E", "condition_id", {**{c:"E" for c in boundary}, **{c:"V" if i<val_count else "T" for i,c in enumerate(rest)}}))
    summary = {}
    for split_id, key, mapping in definitions:
        folder = output / split_id
        folder.mkdir()
        frame = windows.copy()
        frame["role"] = frame[key].map(mapping)
        source_counts = validate_windows(rows, frame, config["max_window"])
        frame.to_csv(folder / "windows.csv", index=False)
        coverage = frame.groupby(["role", "trial_id", "condition_id"]).size().rename("windows").reset_index()
        coverage.to_csv(folder / "coverage.csv", index=False)
        support = {}
        for role in ("T", "V", "E"):
            target_rows = rows.iloc[frame.loc[frame.role == role, "target_index"].to_numpy()]
            support[role] = {c:{"min":float(target_rows[c].min()),"max":float(target_rows[c].max())} for c in XCOLS}
        train_support = support["T"]
        outside = {}
        for role in ("V", "E"):
            target_rows = rows.iloc[frame.loc[frame.role == role, "target_index"].to_numpy()]
            outside[role] = {c:float(((target_rows[c]<train_support[c]["min"]) | (target_rows[c]>train_support[c]["max"])).mean()) for c in XCOLS}
        info = {"split_id": split_id, "grouping": key, "assignment": mapping, "max_window": config["max_window"],
                "rows_sha256": sha256(dataset / "rows.csv.gz"), "windows_sha256": sha256(folder / "windows.csv"),
                "counts": {role:int((frame.role==role).sum()) for role in ("T","V","E")},
                "source_counts": source_counts, "source_overlap": 0, "target_support": support,
                "fraction_outside_train_marginal_range": outside,
                "interpretation": "unseen nominal condition combinations; actual marginal excursions reported" if split_id=="S2_I" else "whole runs" if split_id.startswith("S1") else "nominal highest condenser inlet temperature boundary"}
        write_json(folder / "split.json", info)
        # Whole-condition nested subsets, same V/E for every fraction.
        groups = sorted(frame.loc[frame.role=="T", "condition_id"].unique())
        subsets = {}
        for seed in (101,202,303):
            order2 = np.random.default_rng(seed).permutation(groups).tolist()
            subsets[str(seed)] = {str(f):order2[:max(1, math.ceil(len(groups)*f))] for f in (.25,.5,1.0)}
        write_json(folder / "train_subsets.json", subsets)
        info["data_config_sha256"]=sha256(dataset / "data_config.json")
        info["train_subsets_sha256"]=sha256(folder / "train_subsets.json")
        write_json(folder / "split.json",info)
        summary[split_id] = info["counts"]
    write_json(output / "split_report.json", {"status":"PASS", "splits":summary,"common_window":config["max_window"], "source_overlap":0})
    return summary
