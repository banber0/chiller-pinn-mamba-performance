#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
if [[ "$(uname -s)" != Linux ]]; then echo 'Run this in Ubuntu/WSL2, not Windows PowerShell.' >&2; exit 2; fi
python3.10 --version
nvidia-smi
cuda_root="${CUDA_HOME:-/usr/local/cuda-12.4}"
if [[ ! -x "$cuda_root/bin/nvcc" ]]; then echo 'Install CUDA toolkit 12.4 in Linux first; see USB_TRAINING_CHECKLIST.md.' >&2; exit 2; fi
"$cuda_root/bin/nvcc" --version
if ! "$cuda_root/bin/nvcc" --version | grep -q 'release 12.4'; then echo 'This profile requires nvcc 12.4.' >&2; exit 2; fi
env_path="${CHILLER_ENV_PATH:-$project_root/.venv-wsl2080}"
if [[ -e "$env_path" ]]; then echo "Environment already exists: $env_path. Activate and inspect it, or choose CHILLER_ENV_PATH for a new environment." >&2; exit 2; fi
python3.10 -m venv "$env_path"
source "$env_path/bin/activate"
export CUDA_HOME="$cuda_root"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAX_JOBS="${MAX_JOBS:-2}"
python -m pip install 'pip==25.0.1'
python -m pip install 'torch==2.6.0' --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r server/requirements-wsl2080.txt
python -m pip install -e '.[data,training,test]'
python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(), torch.cuda.get_device_capability())'
MAMBA_FORCE_BUILD=TRUE python -m pip install ../mamba_compat --no-build-isolation --no-deps
python -m pip check
mkdir -p artifacts/protocol
python -m pip freeze > artifacts/protocol/wsl2080_installed.lock.txt
echo "Installation finished; GPU model validation is still required."
echo "Next: source '$env_path/bin/activate' && bash server/preflight.sh"
