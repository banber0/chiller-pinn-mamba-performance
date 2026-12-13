# Chiller PINN–Mamba Performance Study

## 项目介绍

本项目基于 ASHRAE RP-1043 冷水机组试验数据，通过 **PINN 物理参考 + Mamba 历史修正 + 可微相容层**，预测压缩机功率、蒸发器出水温度和冷凝器出水温度。最新代码以本仓库 `main` 分支为准。

完整模型在代码中编号为 **M09**，采用两阶段训练：先训练静态 PINN 参考模型，再冻结参考模型并学习 Mamba 历史修正，最后通过相容层约束能量残差。默认历史窗口为32，静态参数计数为11,558。

| 项目 | 内容 |
|---|---|
| 输入 | 蒸发器/冷凝器进水温度、冷冻水出水设定温度、两侧质量流量 |
| 输出 | 压缩机电功率 `P`、蒸发器出水温度 `TEO`、冷凝器出水温度 `TCO` |
| 派生量 | 制冷量 `Qe`、冷凝侧放热量 `Qc`、`COP` |
| 物理约束 | 热平衡残差 `Qc - Qe - P` 及运行边界 |
| 数据范围 | `normal`、`normal1`、`normal2`，15,573行原始数据、3,510个共同有效预测时刻 |
| 划分 | `S1_1`、`S1_2`、`S1_3`、`S2_I`、`S2_E` |

历史输入不包含目标值。标准化与物理容差只由训练集 T 确定，验证集 V 用于选优，测试集 E 在配置冻结后评价。当前尚未完成目标机 GPU 验收与真实数据训练。

核心代码：[模型结构](src/chiller/models/networks.py) · [两阶段训练](src/chiller/training/runner.py) · [物理约束](src/chiller/physics/torch_ops.py)。研究设计与对比实验见[研究计划](docs/RESEARCH_PLAN.md)和[实现说明](docs/IMPLEMENTATION.md)。

## 环境安装

当前固定配置为 Ubuntu22.04、Python3.10、PyTorch2.6.0/cu124、CUDA工具链12.4，以及官方 Mamba `v2.2.6.post3`。Windows通过WSL2运行；原生Linux直接准备对应环境。详细版本见[环境配置](configs/env_wsl2080.json)。

### 1. 准备操作系统与 CUDA

Windows用户在管理员PowerShell中安装WSL，按提示重启并完成Ubuntu用户创建；已有Ubuntu22.04时无需重复安装：

```powershell
wsl --install -d Ubuntu-22.04
wsl --update
wsl --list --verbose
```

确认Ubuntu使用WSL2。安装说明见[微软WSL文档](https://learn.microsoft.com/windows/wsl/install)。以下命令均在Ubuntu终端执行：

```bash
sudo apt-get update
sudo apt-get install -y python3.10 python3.10-venv python3.10-dev build-essential git wget ca-certificates
nvidia-smi
```

需要安装CUDA12.4编译工具链，使 `/usr/local/cuda-12.4/bin/nvcc` 可用。WSL使用Windows NVIDIA驱动，Linux内部只安装工具链，不安装Linux显示驱动；按[NVIDIA CUDA on WSL说明](https://docs.nvidia.com/cuda/archive/12.4.1/wsl-user-guide/index.html)选择WSL-Ubuntu工具链。原生Linux使用与其发行版对应的CUDA安装源。

```bash
/usr/local/cuda-12.4/bin/nvcc --version
```

### 2. 获取项目与 Mamba 源码

在Linux用户目录下执行，项目与 `mamba_compat` 保持同级：

```bash
mkdir -p "$HOME/chiller-work"
cd "$HOME/chiller-work"
git clone https://github.com/banber0/chiller-pinn-mamba-performance.git performance-study
git clone --branch v2.2.6.post3 --single-branch https://github.com/state-spaces/mamba.git mamba_compat
git -C mamba_compat checkout 10b5d6358f27966f6a40e4bf0baa17a460688128
cd performance-study
```

### 3. 安装 Python 依赖

```bash
mkdir -p artifacts/protocol
set -o pipefail
bash server/install_wsl_env.sh 2>&1 | tee artifacts/protocol/install.log
source .venv-wsl2080/bin/activate
```

安装脚本创建独立虚拟环境、安装固定依赖并从源码编译官方Mamba。首次安装需要联网；若环境已存在，先激活并检查，脚本不会覆盖已有环境。每次打开新终端后，进入项目目录并重新激活环境。

## 训练步骤

以下命令均从 `performance-study` 根目录执行，示例以完整模型 **M09** 为主。

### 1. 准备数据

GitHub不包含训练数据。已有准备数据时，将数据和配套划分分别放到：

```text
artifacts/data/dataset_v1/
artifacts/splits/v1/
```

如果从原始数据构建，先将所需RP-1043原始文件放在 `../raw_data/ChillerData/`，其中包含 `Benchmark Tests/normal.xls`、`normal1.xls` 和 `normal2.xls`，再执行：

```bash
python run.py build-dataset --data-root ../raw_data/ChillerData --config configs/data_v1.json --output artifacts/data/dataset_v1
python run.py make-splits --dataset artifacts/data/dataset_v1 --output artifacts/splits/v1
```

已存在准备数据时跳过构建，不覆盖已有目录，也不混用不同构建版本的数据与划分。数据资格、单位及筛选规则见[数据决策](docs/DATA_DECISIONS.md)。

### 2. 训练前检查

```bash
set -o pipefail
bash server/preflight.sh 2>&1 | tee artifacts/protocol/preflight.log
```

此步骤检查依赖、合成测试、五套数据划分，以及官方Mamba和模型包装的CUDA前后向。全部通过后再训练；问题排查见[FAQ](docs/TRAINING_FAQ.md)。

### 3. 首轮开发训练

```bash
python scripts/make_campaign.py --phase development --splits S1_1 --models M09 --tag dev01 --output artifacts/protocol/dev01_S1_1.json
python scripts/run_campaign.py artifacts/protocol/dev01_S1_1.json --dry-run
python scripts/run_campaign.py artifacts/protocol/dev01_S1_1.json
python scripts/development_report.py --output results/dev01_scores.csv
```

默认配置为窗口32、batch128、学习率0.001、最多200轮、早停patience20，开发seed为17。开发仅使用T/V，不评价E。

训练产物位于 `results/runs/`，队列日志位于 `results/campaign_logs/`。每个run保存配置、环境、逐轮日志、检查点和V预测；M09额外保存冻结参考模型 `reference.pt`。

### 4. 调参

新建候选配置，例如将学习率改为0.0003：

```bash
python scripts/new_candidate.py --output configs/candidates/c01.json --set learning_rate=0.0003
python scripts/make_campaign.py --phase development --splits S1_1 --models M09 --config configs/candidates/c01.json --tag c01 --output artifacts/protocol/c01_S1_1.json
python scripts/run_campaign.py artifacts/protocol/c01_S1_1.json
python scripts/development_report.py --output results/tuning_c01.csv
```

每次使用新的候选文件、tag和输出路径。按V结果选优，每模型/划分/数据预算最多12个完整配置；修改理由与结果可填写到[调参记录模板](docs/TUNING_LOG_TEMPLATE.csv)。队列会跳过已完成任务，但不提供epoch级断点续训。

### 5. 冻结配置与正式训练

完成开发、确认候选后，冻结当前代码与数据下V最优的M09配置，再运行正式三种子实验：

```bash
python scripts/select_configs.py --split S1_1 --models M09
python scripts/make_campaign.py --phase formal --splits S1_1 --models M09 --output artifacts/protocol/formal_S1_1.json
python scripts/run_campaign.py artifacts/protocol/formal_S1_1.json --dry-run
python scripts/run_campaign.py artifacts/protocol/formal_S1_1.json
python scripts/aggregate_results.py --manifest artifacts/protocol/formal_S1_1.json --role E --output results/formal_S1_1_summary
```

正式种子为17、42、2026；队列训练完成后评价E，并附带静态参考A04的推理评价。其他划分分别完成自己的开发、选优和冻结后，再执行对应正式实验。主要报告功率RMSE，同时评价温度、派生量、物理残差和失效率。

### 6. 导出训练结果

在没有训练或其他写入任务运行时执行：

```bash
python scripts/export_results.py --output exports/chiller-results.zip
```

导出文件包含检查点、逐行预测、配置、环境记录、日志、源代码和准备数据，并附SHA256校验文件。论文所需对比、消融与有限数据实验按照[研究计划](docs/RESEARCH_PLAN.md)继续开展。
