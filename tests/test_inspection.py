import csv
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chiller.cli import main
from chiller.data.inspect import inspect_data, time_summary, _describe_sheet


class InspectionTests(unittest.TestCase):
    def test_time_keeps_raw_order_and_gaps(self):
        report = time_summary([0, 10, 20, 20, 5, 15, 55, None, 75])
        self.assertEqual(report["nonpositive_steps"], 2)
        self.assertEqual(report["median_positive_step_raw_units"], 10)
        self.assertEqual(report["gaps_gt_1_5_median"], 1)
        self.assertEqual(report["non_numeric_or_nonfinite_rows"], 1)

    def test_inventory_records_duplicates_without_qualifying_sources(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "raw"
            (root / "Benchmark Tests").mkdir(parents=True)
            for name in ("normal.xls", "normal_copy.xls"):
                (root / "Benchmark Tests" / name).write_bytes(b"inventory fixture, not an Excel workbook")
            output = Path(temp) / "inventory"
            report = inspect_data(root, output, inventory_only=True)
            self.assertEqual(report["summary"]["status"], "INVENTORY_ONLY")
            self.assertEqual(len(report["exact_duplicate_files"]), 1)
            with (output / "raw_manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertTrue(all(row["include_status"] == "REVIEW_REQUIRED" for row in rows))
            self.assertTrue(all(row["source_trial_id"] == "" for row in rows))
            self.assertTrue(all(row["valid_rows"] == "" for row in rows))
            self.assertEqual(json.loads((output / "inspection.json").read_text(encoding="utf-8"))["summary"]["file_count"], 2)

    def test_read_error_is_preserved_and_cli_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "raw"
            (root / "Benchmark Tests").mkdir(parents=True)
            (root / "Benchmark Tests" / "normal.xls").write_bytes(b"fixture")
            with patch("chiller.data.inspect.inspect_workbook", side_effect=ImportError("reader absent")):
                code = main(["inspect-data", "--data-root", str(root), "--output", str(Path(temp) / "out")])
            self.assertEqual(code, 2)
            data = json.loads((Path(temp) / "out" / "inspection.json").read_text(encoding="utf-8"))
            self.assertIn("reader absent", data["files"][0]["errors"][0]["error"])

    def test_status_codes_are_reported_without_interpretation(self):
        report = _describe_sheet("Complete Data Set", [
            ["Time", "Unit Status", "Active Fault"], [0, 20, 0], [10, 20, 8],
        ], 3)
        self.assertEqual(report["status_code_counts"]["Active Fault"], {"0": 1, "8": 1})
        self.assertIn("TEI", report["missing_required_columns"])

    def test_source_directory_cannot_be_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "Benchmark Tests").mkdir()
            (root / "Benchmark Tests" / "normal.xls").write_bytes(b"fixture")
            with self.assertRaises(ValueError):
                inspect_data(root, root / "generated", inventory_only=True)
            self.assertFalse((root / "generated").exists())

    @unittest.skipUnless(importlib.util.find_spec("openpyxl"), "optional openpyxl not installed")
    def test_real_xlsx_reader_preserves_sheets_and_fault_codes(self):
        import openpyxl
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "raw"
            (root / "Benchmark Tests").mkdir(parents=True)
            book = openpyxl.Workbook()
            sheet = book.active
            sheet.title = "Complete Data Set"
            sheet.append(["Time", "TEI", "TCI", "TWE_set", "FWE", "FWC", "kW", "TEO", "TCO", "Active Fault"])
            sheet.append([0, 12, 25, 7, 10, 10, 30, 7, 31, 0])
            sheet.append([10, 12, 25, 7, 10, 10, 30, 7, 31, 8])
            book.create_sheet("Steady States").append(["Test"])
            book.save(root / "Benchmark Tests" / "normal.xlsx")
            book.close()
            report = inspect_data(root, Path(temp) / "out")
            self.assertEqual(report["summary"]["status"], "INSPECTED_NOT_QUALIFIED")
            details = report["files"][0]["sheets"][0]
            self.assertEqual(details["missing_required_columns"], [])
            self.assertEqual(details["raw_rows"], 2)
            self.assertEqual(details["status_code_counts"]["Active Fault"], {"0": 1, "8": 1})


if __name__ == "__main__":
    unittest.main()
