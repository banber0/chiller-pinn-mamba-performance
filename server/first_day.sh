#!/usr/bin/env bash
# Must be explicitly invoked on the target computer. Trains real data on T/V only.
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
tag="${1:-day1}"
python scripts/make_campaign.py --phase development --splits S1_1 --models M00 M01 M02 M03 M04 M05 M06 M07 M08 M09 --tag "$tag" --output "artifacts/protocol/${tag}_S1_1.json"
python scripts/run_campaign.py "artifacts/protocol/${tag}_S1_1.json" --dry-run
python scripts/run_campaign.py "artifacts/protocol/${tag}_S1_1.json"
python scripts/aggregate_results.py --manifest "artifacts/protocol/${tag}_S1_1.json" --role V --output "results/${tag}_S1_1_summary"
python scripts/development_report.py --output "results/${tag}_development.csv"
echo 'S1_1 development finished. Inspect V and training curves before freezing. No E was evaluated.'
