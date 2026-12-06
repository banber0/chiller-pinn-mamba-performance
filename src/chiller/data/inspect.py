import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

REQUIRED_COLUMNS = ("Time", "TEI", "TCI", "TWE_set", "FWE", "FWC", "kW", "TEO", "TCO")
SHEETS = ("Complete Data Set", "Reduced Data Set", "Steady States")
MANIFEST_FIELDS = (
    "file_id", "relative_path", "file_sha256", "sheet", "candidate_source_id",
    "source_trial_id", "protocol_description", "normal_status_evidence",
    "include_status", "exclusion_reason", "raw_rows", "valid_rows", "original_units",
)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def time_summary(values):
    """Describe raw order without sorting, deleting, or repairing rows."""
    numeric = [
        float(value) if isinstance(value, (int, float)) and not isinstance(value, bool)
        and math.isfinite(value) else None for value in values
    ]
    steps = [b - a for a, b in zip(numeric, numeric[1:]) if a is not None and b is not None]
    positive = [step for step in steps if step > 0]
    median = statistics.median(positive) if positive else None
    return {
        "numeric_rows": sum(value is not None for value in numeric),
        "non_numeric_or_nonfinite_rows": sum(value is None for value in numeric),
        "nonpositive_steps": sum(step <= 0 for step in steps),
        "median_positive_step_raw_units": median,
        "gaps_gt_1_5_median": sum(step > 1.5 * median for step in positive) if median else None,
        "time_unit": "UNVERIFIED",
    }


def _describe_sheet(name, rows, ncols):
    if not rows:
        raise ValueError(f"Empty sheet: {name}")
    headers = [str(value).strip() for value in rows[0]]
    data = rows[1:]
    info = {"sheet": name, "raw_rows": len(data), "columns": ncols, "headers": headers}
    info["missing_required_columns"] = [column for column in REQUIRED_COLUMNS if column not in headers]
    if name == "Complete Data Set" and "Time" in headers:
        index = headers.index("Time")
        info["time"] = time_summary([row[index] if index < len(row) else None for row in data])
    info["status_code_counts"] = {}
    for column in ("Unit Status", "Active Fault"):
        if column in headers:
            index = headers.index(column)
            info["status_code_counts"][column] = dict(Counter(
                str(row[index]) if index < len(row) else "MISSING" for row in data
            ))
    return info


def inspect_workbook(path):
    """Read workbook representations independently; one damaged sheet does not hide the others."""
    details, errors, notes = [], [], []
    is_notes = path.stem.lower() == "read me first"
    if path.suffix.lower() == ".xls":
        import xlrd
        book = xlrd.open_workbook(str(path), on_demand=True)
        try:
            names = book.sheet_names()
            for name in names:
                if not is_notes and name not in SHEETS:
                    continue
                try:
                    sheet = book.sheet_by_name(name)
                    rows = [sheet.row_values(index) for index in range(sheet.nrows)]
                    if is_notes:
                        notes.append({"sheet": name, "rows": rows})
                    else:
                        details.append(_describe_sheet(name, rows, sheet.ncols))
                except Exception as exc:
                    errors.append({"sheet": name, "error": f"{type(exc).__name__}: {exc}"})
        finally:
            book.release_resources()
    else:
        import openpyxl
        book = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            names = book.sheetnames
            for name in names:
                if not is_notes and name not in SHEETS:
                    continue
                try:
                    sheet = book[name]
                    rows = list(sheet.values)
                    if is_notes:
                        notes.append({"sheet": name, "rows": rows})
                    else:
                        details.append(_describe_sheet(name, rows, sheet.max_column))
                except Exception as exc:
                    errors.append({"sheet": name, "error": f"{type(exc).__name__}: {exc}"})
        finally:
            book.close()
    if not is_notes and "Complete Data Set" not in names:
        errors.append({"sheet": "Complete Data Set", "error": "Missing primary time-series sheet"})
    return {"sheet_names": names, "sheets": details, "errors": errors, "source_notes": notes}


def inspect_data(data_root, output, inventory_only=False):
    root, output = Path(data_root).resolve(), Path(output).resolve()
    benchmark = root / "Benchmark Tests"
    if not benchmark.is_dir():
        raise ValueError(f"Missing candidate directory: {benchmark}")
    files = sorted(
        (path for path in benchmark.iterdir() if path.is_file() and path.suffix.lower() in (".xls", ".xlsx")),
        key=lambda path: path.name.lower(),
    )
    if not files:
        raise ValueError(f"No Excel candidates found: {benchmark}")
    files += [root / name for name in ("read me first.xls", "read me first.xlsx") if (root / name).is_file()]
    if output.is_relative_to(root):
        raise ValueError("Inspection output must be outside the read-only raw-data directory")
    output.mkdir(parents=True, exist_ok=False)
    entries, manifest, hashes = [], [], defaultdict(list)
    for path in files:
        relative = path.relative_to(root).as_posix()
        entry = {"relative_path": relative, "errors": [], "sheets": []}
        try:
            digest = file_sha256(path)
            entry["file_sha256"] = digest
            hashes[digest].append(relative)
            if not inventory_only:
                entry.update(inspect_workbook(path))
        except Exception as exc:
            entry["errors"].append({"error": f"{type(exc).__name__}: {exc}"})
        entries.append(entry)
        for sheet in entry["sheets"] or [{}]:
            manifest.append({
                "file_id": entry.get("file_sha256", ""), "relative_path": relative,
                "file_sha256": entry.get("file_sha256", ""), "sheet": sheet.get("sheet", ""),
                "candidate_source_id": relative, "source_trial_id": "",
                "protocol_description": "", "normal_status_evidence": "",
                "include_status": "REVIEW_REQUIRED", "exclusion_reason": "",
                "raw_rows": sheet.get("raw_rows", ""), "valid_rows": "", "original_units": "UNVERIFIED",
            })
    errors = sum(len(entry["errors"]) for entry in entries)
    summary = {
        "status": "INSPECTION_INCOMPLETE" if errors else "INVENTORY_ONLY" if inventory_only else "INSPECTED_NOT_QUALIFIED",
        "file_count": len(entries), "error_count": errors,
        "qualified_trial_count": None, "valid_training_rows": None,
        "raw_source_unchanged": "Tool opens source files for reading only",
        "output": str(output),
    }
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "data_root": str(root),
        "summary": summary, "files": entries,
        "exact_duplicate_files": [paths for paths in hashes.values() if len(paths) > 1],
        "qualification": "NOT_PERFORMED: file names and status codes do not establish normal trial identity",
        "source_row_id_rule_for_future_build": "file_sha256 + sheet + original_1_based_Excel_row",
    }
    (output / "inspection.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    with (output / "raw_manifest.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(manifest)
    lines = [
        "# Data quality inspection", "", f"Status: {summary['status']}",
        f"Files: {len(entries)}; read errors: {errors}.", "",
        "This is an inventory/structural inspection, not data qualification or a trainable dataset.", "",
        "Pending: normal identity, status-code meanings, independent trial identity, units, power boundary,",
        "fluid properties, quasi-steady rules, condition mapping, near-duplicates, splits and windows.", "",
        "All sources remain REVIEW_REQUIRED. Valid row/trial counts are unknown.",
        "Reduced Data Set and Steady States are representations of their source trial, not independent trials.",
        "See inspection.json for worksheet details, source notes and individual errors.", "",
    ]
    (output / "data_quality_report.md").write_text("\n".join(lines), encoding="utf-8")
    return report
