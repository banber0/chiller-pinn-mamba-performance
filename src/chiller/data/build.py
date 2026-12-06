from pathlib import Path
import numpy as np
import pandas as pd

from ..io import read_json, write_json, sha256

XCOLS = ["T_e_in_C", "T_c_in_C", "T_e_set_C", "m_e_kg_s", "m_c_kg_s"]
YCOLS = ["P_kW", "T_e_out_C", "T_c_out_C"]
MATCH = ["TEI", "TEO", "TCI", "TCO", "kW", "FWE", "FWC"]
GPM_TO_M3_S = 0.003785411784 / 60
TON_TO_KW = 3.5168528421
NOMINAL_TCI = [85,85,85,75,75,75,70,65,62,85,85,85,75,75,75,70,62,62,80,80,80,70,70,70,65,62,62]


def read_sheet(book, name):
    sheet = book.sheet_by_name(name)
    return pd.DataFrame([sheet.row_values(i) for i in range(1, sheet.nrows)], columns=[str(c).strip() for c in sheet.row_values(0)])


def recover_intervals(complete, reduced, steady, atol):
    """Restore original summary provenance, not a model-driven condition classifier."""
    values = reduced[MATCH].to_numpy(float)
    means = np.stack([values[i:i + 5].mean(0) for i in range(len(values) - 4)])
    raw = complete[MATCH].to_numpy(float)
    intervals = []
    for k, target in enumerate(steady[MATCH].to_numpy(float), 1):
        errors = np.max(np.abs(means - target), axis=1)
        candidates = np.flatnonzero(errors <= atol)
        if len(candidates) != 1:
            raise ValueError(f"Test {k}: expected unique 5-point summary match, got {len(candidates)}")
        reduced_start = int(candidates[0])
        indices = []
        for row in values[reduced_start:reduced_start + 5]:
            hits = np.flatnonzero(np.max(np.abs(raw - row), axis=1) <= atol)
            if len(hits) != 1:
                raise ValueError(f"Test {k}: reduced-to-complete match not unique")
            indices.append(int(hits[0]))
        if not all(b - a == 12 for a, b in zip(indices, indices[1:])):
            raise ValueError(f"Test {k}: unexpected reduced row stride: {indices}")
        times = complete.iloc[indices]["Time"].to_numpy(float)
        reduced_time = reduced.iloc[reduced_start:reduced_start+5, 0].to_numpy(float) * 60
        if not np.allclose(times, reduced_time, atol=0.05, rtol=0):
            raise ValueError("Seconds/minutes cross-check failed")
        intervals.append({"condition_id": f"C{k:02d}", "test_number": k,
                          "target_start": indices[0], "target_end": indices[-1],
                          "matched_raw_indices": indices, "mean_match_max_error": float(errors[reduced_start]),
                          "nominal_TEO_F": 50 - 5 * ((k - 1) // 9), "nominal_TCI_F": NOMINAL_TCI[k - 1],
                          "nominal_load_rank": 2 - (k - 1) % 3})
    if len(intervals) != 27:
        raise ValueError("Expected 27 original condition summaries")
    return intervals


def process_trial(root, trial, config):
    import xlrd
    path = Path(root) / "Benchmark Tests" / (trial + ".xls")
    digest = sha256(path)
    book = xlrd.open_workbook(str(path), on_demand=True)
    try:
        raw = read_sheet(book, "Complete Data Set")
        intervals = recover_intervals(raw, read_sheet(book, "Reduced Data Set"), read_sheet(book, "Steady States"), config["steady_mean_match_atol"])
    finally:
        book.release_resources()
    frame = pd.DataFrame({"trial_id": trial, "raw_index": np.arange(len(raw)), "excel_row": np.arange(len(raw)) + 2,
                          "time_s": raw["Time"].to_numpy(float)})
    frame["source_row_id"] = [f"{digest}:Complete Data Set:{i}" for i in frame.excel_row]
    for source, target in zip(["TEI", "TCI", "TWE_set", "TEO", "TCO"], [XCOLS[0], XCOLS[1], XCOLS[2], YCOLS[1], YCOLS[2]]):
        frame[target] = (raw[source].to_numpy(float) - 32) * 5 / 9
    frame["m_e_kg_s"] = raw.FWE.to_numpy(float) * GPM_TO_M3_S * config["rho_kg_m3"]
    frame["m_c_kg_s"] = raw.FWC.to_numpy(float) * GPM_TO_M3_S * config["rho_kg_m3"]
    frame["P_kW"] = raw["kW"].to_numpy(float)
    frame["unit_status"] = raw["Unit Status"].to_numpy(float)
    frame["active_fault"] = raw["Active Fault"].to_numpy(float)
    cp = config["cp_kJ_kg_K"]
    frame["Qe_kW"] = frame.m_e_kg_s * cp * (frame.T_e_in_C - frame.T_e_out_C)
    frame["Qc_kW"] = frame.m_c_kg_s * cp * (frame.T_c_out_C - frame.T_c_in_C)
    frame["COP"] = np.divide(frame.Qe_kW, frame.P_kW, out=np.full(len(frame), np.nan), where=frame.P_kW.to_numpy() > 0)
    frame["rE_kW"] = frame.Qc_kW - frame.Qe_kW - frame.P_kW
    frame["Qe_original_kW"] = raw["Evap Tons"].to_numpy(float) * TON_TO_KW
    frame["Qc_original_kW"] = raw["Cond Tons"].to_numpy(float) * TON_TO_KW
    frame["COP_original"] = raw.COP.to_numpy(float)
    reasons = {
        "nonfinite": ~np.isfinite(frame[XCOLS + YCOLS + ["time_s"]].to_numpy(float)).all(1),
        "not_running_ok": frame.unit_status.to_numpy() != config["required_status"],
        "active_alarm": frame.active_fault.to_numpy() != config["required_fault"],
        "power_below_domain": frame.P_kW.to_numpy() <= config["min_power_kW"],
        "nonpositive_flow": (frame.m_e_kg_s <= 0).to_numpy() | (frame.m_c_kg_s <= 0).to_numpy(),
        "noncooling_temperature_order": (frame.Qe_kW <= 0).to_numpy() | (frame.Qc_kW <= 0).to_numpy(),
    }
    valid = ~np.logical_or.reduce(list(reasons.values()))
    dt = frame.time_s.diff().to_numpy()
    breaks = ~valid | np.r_[True, ~valid[:-1]] | (dt < config["time_step_min_s"]) | (dt > config["time_step_max_s"])
    frame["segment_id"] = [f"{trial}:S{x:03d}" for x in np.cumsum(breaks)]
    frame["valid_running"] = valid
    frame["row_exclusion_reason"] = [";".join(name for name, mask in reasons.items() if mask[i]) for i in range(len(frame))]
    frame["condition_id"] = ""
    frame["in_reference_interval"] = False
    for record in intervals:
        a, b = record["target_start"], record["target_end"]
        start = max(0, a - config["max_window"] + 1)
        if (frame.loc[start:b, "condition_id"] != "").any():
            raise ValueError("Condition context overlaps another condition")
        frame.loc[start:b, "condition_id"] = record["condition_id"]
        frame.loc[a:b, "in_reference_interval"] = True
        record.update({"trial_id": trial, "start_excel_row": a+2, "end_excel_row": b+2,
                       "time_start_s": float(frame.loc[a, "time_s"]), "time_end_s": float(frame.loc[b, "time_s"])})
    stable = np.zeros(len(frame), dtype=bool)
    for _, group in frame[valid].groupby("segment_id", sort=False):
        rolling = group.rolling(config["steady_window"], min_periods=config["steady_window"])
        tstd = rolling[["T_e_in_C", "T_c_in_C", "T_e_out_C", "T_c_out_C"]].std(ddof=0)
        fcv = rolling[["m_e_kg_s", "m_c_kg_s"]].std(ddof=0) / rolling[["m_e_kg_s", "m_c_kg_s"]].mean()
        pcv = rolling.P_kW.std(ddof=0) / rolling.P_kW.mean()
        setrange = rolling.T_e_set_C.max() - rolling.T_e_set_C.min()
        ok = (tstd <= config["temperature_std_max_C"]).all(1) & (fcv <= config["flow_cv_max"]).all(1) & (pcv <= config["power_cv_max"]) & (setrange <= 1e-10)
        stable[group.index] = ok.to_numpy()
    frame["quasi_steady"] = stable
    frame["eligible_target"] = frame.in_reference_interval & stable & valid
    cross = {}
    for quantity in ["Qe", "Qc", "COP"]:
        ours = quantity if quantity == "COP" else quantity + "_kW"
        original = quantity + "_original" + ("" if quantity == "COP" else "_kW")
        mask = valid & frame.in_reference_interval.to_numpy() & (frame[original].to_numpy() > 0)
        err = frame.loc[mask, ours] - frame.loc[mask, original]
        rel = err / frame.loc[mask, original]
        cross[quantity] = {"n": int(mask.sum()), "median_relative_difference": float(rel.median()),
                           "p95_absolute_relative_difference": float(rel.abs().quantile(.95)), "mae": float(err.abs().mean())}
    info = {"trial_id": trial, "file": str(path.relative_to(root)).replace('\\','/'), "file_sha256": digest,
            "raw_rows": len(frame), "running_rows": int(valid.sum()), "eligible_targets_before_window": int(frame.eligible_target.sum()),
            "excluded_counts_nonexclusive": {name: int(mask.sum()) for name, mask in reasons.items()}, "crosscheck": cross}
    return frame, intervals, info


def build_dataset(data_root, config_path, output):
    root, output = Path(data_root).resolve(), Path(output).resolve()
    if output.is_relative_to(root):
        raise ValueError("Output must be outside raw source")
    config = read_json(config_path)
    output.mkdir(parents=True, exist_ok=False)
    frames, intervals, reports = [], [], []
    for trial in config["included_trials"]:
        frame, records, report = process_trial(root, trial, config)
        frames.append(frame); intervals.extend(records); reports.append(report)
    data = pd.concat(frames, ignore_index=True)
    if len({report["file_sha256"] for report in reports}) != len(reports):
        raise ValueError("Duplicate trial files")
    # Identical full 64-row measurement sequences indicate a duplicated export, not an independent trial.
    seen, duplicate_windows = {}, []
    for trial, frame in data.groupby("trial_id", sort=False):
        values = frame[XCOLS + YCOLS].to_numpy().round(8)
        for start in range(len(frame) - 63):
            if not frame.iloc[start:start+64].valid_running.all():
                continue
            import hashlib
            key = hashlib.sha256(values[start:start+64].tobytes()).hexdigest()
            if key in seen and seen[key] != trial:
                duplicate_windows.append([seen[key], trial, start])
            seen[key] = trial
    if duplicate_windows:
        raise ValueError(f"Cross-trial duplicated 64-row sequences: {duplicate_windows[:3]}")
    data.to_csv(output / "rows.csv.gz", index=False, compression="gzip", float_format="%.12g")
    pd.DataFrame(intervals).drop(columns=["matched_raw_indices"]).to_csv(output / "reference_intervals.csv", index=False)
    write_json(output / "interval_provenance.json", intervals)
    write_json(output / "data_config.json", config)
    report = {"status": "BUILT", "protocol_version": config["protocol_version"], "trials": reports,
              "raw_rows": len(data), "eligible_targets_before_window": int(data.eligible_target.sum()),
              "cross_trial_exact_64row_duplicates": 0, "near_duplicate_limit": "Temporal alignment and normal-run differences are reported; no claim of exhaustive approximate duplicate detection", 
              "rows_sha256": sha256(output / "rows.csv.gz"), "config_sha256": sha256(output / "data_config.json")}
    write_json(output / "build_report.json", report)
    return report
