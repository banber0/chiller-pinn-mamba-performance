#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
python_bin="${PYTHON_BIN:-python}"
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
"$python_bin" run.py doctor --output "artifacts/protocol/server_environment_${stamp}.json"
"$python_bin" -m pip check
"$python_bin" -c 'import torch, numpy, pandas, sklearn, xgboost, xlrd, openpyxl; assert torch.cuda.is_available(), "CUDA unavailable"'
"$python_bin" -m unittest discover -s tests -v 2>&1 | tee "artifacts/protocol/server_tests_${stamp}.log"
"$python_bin" scripts/verify_pretraining.py --dataset artifacts/data/dataset_v1 --splits artifacts/splits/v1 --output "artifacts/protocol/server_data_checks_${stamp}.json"
"$python_bin" run.py smoke-mamba --output "artifacts/protocol/mamba_smoke_${stamp}.json"
"$python_bin" scripts/smoke_neural_server.py
"$python_bin" -m pip freeze > "artifacts/protocol/requirements_server_${stamp}.lock.txt"
echo 'Preflight passed. No real-data training has been launched.'
