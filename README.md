# Chiller PINN–Mamba Performance Study

**冷水机组性能建模：PINN 物理参考 + Mamba 历史修正 + 可微相容层。**

本项目基于 ASHRAE RP-1043 冷机试验数据，研究如何结合当前工况、运行历史和热平衡约束，预测压缩机功率及蒸发器、冷凝器出水温度。仓库提供数据处理、基线与消融模型、两阶段训练、验证集选优、配置冻结和结果导出流程。

**只使用 `main` 分支当前版本。** 唯一训练入口为 [训练操作清单](docs/USB_TRAINING_CHECKLIST.md) · [研究计划](docs/RESEARCH_PLAN.md) · [模型实现](docs/IMPLEMENTATION.md) · [常见问题](docs/TRAINING_FAQ.md)

> **当前状态（2026-12-13）：** 已交付训练前工程与 Windows/WSL 迁移流程；23 项本地合成测试通过，五套准备数据划分检查通过。目标机 CUDA/Mamba 验收和真实数据训练尚未完成，当前没有实测模型排名或性能提升结论。

## 从哪里开始

| 你的目标 | 入口 |
|---|---|
| 换一台 Windows 电脑开始训练 | [完整训练清单](docs/USB_TRAINING_CHECKLIST.md)：安装 → 预检 → 首轮开发 → 调参 → 正式实验 |
| 在 Linux 服务器部署 | [服务器手册](docs/SERVER_TRAINING.md)，先选定环境配置 |
| 理解研究问题和实验设计 | [研究计划](docs/RESEARCH_PLAN.md)、[研究契约](docs/RESEARCH_CONTRACT.md) |
| 查看已经完成与尚未完成的工作 | [工程进度](docs/BUILD_STATUS.md)、[USB 交付报告](docs/USB_RELEASE_REPORT.md) |
| 修改模型或排查训练问题 | [实现说明](docs/IMPLEMENTATION.md)、[FAQ](docs/TRAINING_FAQ.md) |

## 任务与方法

输入为当前及历史工况 `[TEI, TCI, TWE_set, m_e, m_c]`，输出为 `[P, TEO, TCO]`。

| 变量 | 含义 | 工程单位 |
|---|---|---|
| `TEI` / `TCI` | 蒸发器 / 冷凝器进水温度 | °C |
| `TWE_set` | 冷冻水出水设定温度 | °C |
| `m_e` / `m_c` | 蒸发器 / 冷凝器水侧质量流量 | kg/s |
| `P` | 压缩机电机瞬时电功率 | kW |
| `TEO` / `TCO` | 蒸发器 / 冷凝器出水温度 | °C |

历史窗口不包含目标值。制冷量 `Qe`、冷凝侧放热量 `Qc` 和 `COP` 由输入及预测值派生，热平衡残差定义为 `Qc - Qe - P`。

完整方法 M09 分两阶段训练：先训练静态 PINN 参考模型，再冻结参考模型并学习 Mamba 历史修正。修正后的输出经过可微相容层，使能量残差落入由训练集确定的容差区间。运行边界由软损失和失效统计处理；相容层本身不保证正功率或温度顺序。

### 模型与对照

| ID | 模型 | 作用 |
|---|---|---|
| M00 | 出水温度直接取设定值 | 温度子任务基线，不参与三输出排名 |
| M01 | 二阶多项式 + Ridge | 传统静态基线 |
| M02 | XGBoost，当前工况 | 非线性静态基线 |
| M03 | XGBoost，当前量与历史统计 | 传统历史信息基线 |
| M04 | MLP | 纯数据静态基线 |
| M05 | MLP + 热平衡 / 运行边界损失 | 静态 PINN |
| M06 | LSTM | 普通时序基线 |
| M07 | 官方 Mamba-1 | 状态空间时序基线 |
| M08 | Mamba-1 + 物理软损失 | 时序物理基线 |
| **M09** | **冻结 PINN 参考 + Mamba 修正 + 相容层** | **完整方法** |

A01–A09 分别检验相容层、推理后处理、直接预测与参考修正、静态参考、历史长度、历史顺序、LSTM 替代、全部物理约束和 raw 能量惩罚。A02/A04 复用检查点进行推理，其余配对关系见[实现说明](docs/IMPLEMENTATION.md)。

默认 M09 的静态参数计数为 11,558，窗口长度为 32；参数量小不等于已完成显存、速度或精度测量。

## 数据与评估协议

当前 `v1` 纳入三个正常重复试验：`normal`、`normal1`、`normal2`。

| 项目 | 当前准备结果 |
|---|---|
| 原始行数 | 15,573 |
| 共同有效预测时刻 | 3,510 |
| 主模型历史窗口 | 16 / 32 / 64；A05 使用 1，目标集合保持一致 |
| 固定划分 | `S1_1`、`S1_2`、`S1_3`、`S2_I`、`S2_E` |
| 划分类型 | 整试验留出、整工况留出、高冷凝入口温度留出 |
| 有限数据实验 | 按工况组嵌套抽取 25% / 50% / 100%，固定验证集与测试集 |

`T`、`V`、`E` 分别表示训练集、验证集和测试集。输入标准化、输出尺度及物理容差只用 `T` 拟合；开发阶段只使用 `T/V`，按 `V` 选优并冻结后才评价 `E`。验证选择分数为按试验/工况组等权的三输出标准化 MSE，正式首要指标为组等权功率 RMSE，并报告温度、派生量、物理残差和失效率。

开发 seed 固定为 `17`，每模型/划分/数据预算最多 12 个完整配置。正式训练通常使用 `17 / 42 / 2026` 三个种子；M00/M01 只运行一个种子。数据、划分、超参数和代码身份均参与检查。

数据来源与排除依据见[数据决策](docs/DATA_DECISIONS.md)；归档范围、已知读取问题和重建说明见[数据迁移说明](docs/DATA_PORTABILITY.md)。

## GitHub 仓库与完整训练包

**克隆本仓库得到代码和文档，不会自动下载训练数据。**

| 内容 | GitHub 仓库 | 本地 USB 训练包 |
|---|---|---|
| 项目代码、配置、脚本、测试、文档 | 包含 | 包含 |
| 准备数据与五套固定划分 | 不包含，受 `.gitignore` 排除 | 包含 |
| 当前本地 Chiller Data 目录的 73 个原始文件 | 不包含 | 包含 |
| 两份原数据技术报告 | 不包含 | 包含 |
| 两份固定官方 Mamba 源码快照 | 记录版本，不内嵌源码 | 包含 |
| 已安装的 WSL / CUDA / Python 环境 | 不包含 | 不包含，首次安装需联网 |
| 真实训练结果 | 尚未产生 | 尚未产生 |

当前本地交付文件名为 `chiller-usb-20261207.zip`，不作为 GitHub Release 附件发布。它附带逐文件校验清单及 ZIP 的 SHA256。所谓完整原始数据，指本地上述目录的完整副本；故障和干预数据保留归档，不自动加入正常性能训练。

## 安装与首轮训练

### 1. 准备目录

已有完整训练包：将 ZIP 复制到电脑硬盘，核对 SHA256 后解压，再按[训练清单](docs/USB_TRAINING_CHECKLIST.md)复制到 WSL 的 Linux 文件系统中。

只获取源码：

```bash
git clone https://github.com/banber0/chiller-pinn-mamba-performance.git performance-study
cd performance-study
```

运行下面的安装与训练命令前，需要另外准备 `artifacts/data/dataset_v1/`、`artifacts/splits/v1/`，以及项目同级的 `mamba_compat/` 官方源码。固定版本记录在 [upstream_sources.json](configs/upstream_sources.json)。已有训练包可提供这些文件；自行使用原始数据重建时，遵循[数据迁移说明](docs/DATA_PORTABILITY.md)，不要混用重建数据和旧划分。

完整包解压后的结构：

```text
chiller-usb/
├── START_HERE.md
├── bundle_manifest.json
├── performance-study/       # 在此目录执行项目命令
├── raw_data/ChillerData/    # 原始归档
├── source_reports/         # 数据技术报告
├── mamba_compat/            # 本次 WSL 配置安装的官方源码
└── mamba/                   # 原始官方快照，用于追溯
```

### 2. 安装并验收环境

仓库已准备以下固定 WSL 环境配置，**目标 GPU 上尚待验收**：

| 组件 | 本次配置 |
|---|---|
| Windows 训练环境 | WSL2 + Ubuntu 22.04 |
| Python | 3.10 |
| PyTorch | 2.6.0，CUDA 12.4 wheel |
| CUDA 编译工具链 | 12.4 |
| 官方 Mamba | `v2.2.6.post3`，安装自 `../mamba_compat` |

按[训练清单 C–E 节](docs/USB_TRAINING_CHECKLIST.md)先完成 WSL、Windows 显卡驱动及 CUDA 工具链准备，再在 Ubuntu 终端、项目根目录执行：

```bash
# 仅完整包具有 bundle_manifest.json；在修改包内文件前校验
python3 scripts/verify_bundle.py ..

# 首次安装：创建独立环境并编译官方 Mamba，不启动训练
bash server/install_wsl_env.sh
source .venv-wsl2080/bin/activate

# 检查依赖、合成测试、真实数据划分及官方 Mamba CUDA 前后向
bash server/preflight.sh
```

仅从 GitHub 克隆时跳过 `verify_bundle.py`；其余命令仍要求数据与上游源码已就位。安装失败的处理和日志保存命令见[FAQ](docs/TRAINING_FAQ.md)与[完整清单](docs/USB_TRAINING_CHECKLIST.md)。

当前统一使用 `env_wsl2080.json` 与 `mamba_compat` 安装路线；原始上游版本记录仅用于追溯。Linux 服务器同样遵循此训练流程，平台准备差异见[服务器说明](docs/SERVER_TRAINING.md)。CPU 合成测试不能代替官方 Mamba 的 CUDA 验收。

### 3. 运行 S1_1 开发实验

**仅在预检全部通过后执行；这一步会开始真实数据训练。**

```bash
source .venv-wsl2080/bin/activate
bash server/first_day.sh day1
```

脚本依次运行 M00–M09，默认窗口 32、batch 128、最多 200 轮、早停 patience 20；输出 `results/day1_development.csv` 和每个 run 的日志、检查点及 V 预测。本轮不评价测试集 E。

### 4. 调参、选优与正式实验

下面示例新建候选配置并调整学习率，保留原配置和历史结果：

```bash
python scripts/new_candidate.py --output configs/candidates/c01.json --set learning_rate=0.0003
python scripts/make_campaign.py --phase development --splits S1_1 --models M04 M05 M06 M07 M08 M09 --config configs/candidates/c01.json --tag c01 --output artifacts/protocol/c01_S1_1.json
python scripts/run_campaign.py artifacts/protocol/c01_S1_1.json --dry-run
python scripts/run_campaign.py artifacts/protocol/c01_S1_1.json
python scripts/development_report.py --output results/tuning_after_c01.csv
```

每次使用新的候选文件、tag 和输出路径，在[调参记录模板](docs/TUNING_LOG_TEMPLATE.csv)中记录修改理由与 V 结果。检查训练曲线后，在其余划分分别开展开发、选优并冻结；再执行正式三种子、配对消融、有限数据与效率实验。完整命令和停止标准见[清单 G–K 节](docs/USB_TRAINING_CHECKLIST.md)。

队列支持跳过已完成任务，不提供 epoch 级断点续训。失败后保留原日志，按[FAQ](docs/TRAINING_FAQ.md)处理，避免覆盖已有结果。

### 5. 导出结果

停止写入训练产物后执行：

```bash
python scripts/export_results.py --output exports/chiller-return-day1.zip
```

导出包包含检查点、预测、配置、环境记录、日志、代码和准备数据，并生成 SHA256 文件。原始数据和上游源码继续由最初的 USB 包备份。真实结果返回后，再开展统计分析、论文图表与结论审计。

## 项目结构

```text
performance-study/
├── configs/                 # 数据协议、开发配置、环境配置
│   └── frozen/              # V 选优后生成的正式配置
├── src/chiller/
│   ├── data/                # Excel读取、单位转换、连续段、划分、窗口
│   ├── models/              # MLP、LSTM、官方Mamba与两阶段模型
│   ├── physics/             # 热平衡、软损失、可微相容层
│   ├── training/            # 训练、参考冻结、检查点及预测
│   └── evaluation/          # 逐行、逐工况和整体评价
├── scripts/                 # 候选、队列、选优、汇总、测速、打包与导出
├── server/                  # 安装、硬件检查、预检及首轮训练入口
├── tests/                   # 合成数值与端到端回归检查
├── docs/                    # 研究计划、数据决策与操作手册
├── artifacts/               # 本地数据、划分、验证证据；不随Git分发
├── results/                 # 本地运行产物；不随Git分发
└── run.py                   # 命令行入口
```

有效起点配置为 [data_v1.json](configs/data_v1.json) 与 [train_development.json](configs/train_development.json)。早期配置草稿、重复文档和旧打包入口已从当前版本移除。

## 验证与复现状态

| 检查 | 当前状态 |
|---|---|
| 本地合成回归 | 23 项通过，0 失败、0 错误、0 跳过 |
| 五套准备数据划分 | 来源隔离、T 独占预处理、窗口和嵌套预算检查通过 |
| USB 包迁移 | 文件完整性通过；仅从包内原始文件重建的数据逐值一致 |
| 目标机官方 Mamba CUDA | 待执行 `preflight.sh` |
| 真实训练与正式比较 | 待执行 |

上述为训练前工程验证，详细记录见[USB 交付报告](docs/USB_RELEASE_REPORT.md)。报告引用的本地 `artifacts/protocol/` 证据随训练包保存，不随 Git 分发。

已安装依赖后，可单独运行合成测试；真实数据检查需先准备对应目录：

```bash
python -m unittest discover -s tests -v
python scripts/verify_pretraining.py --dataset artifacts/data/dataset_v1 --splits artifacts/splits/v1 --output artifacts/protocol/check_again.json
```

## 上游实现与资料

Mamba 骨干使用官方实现，版本与来源记录在 [upstream_sources.json](configs/upstream_sources.json)。原 PINNs 仓库用于历史参考；本项目的代数热平衡回归器由 PyTorch 实现。数据单位、试验资格与来源解释见[数据决策](docs/DATA_DECISIONS.md)。

本仓库目前未声明项目开源许可证；代码公开可见不等于已授予任意使用或再分发许可。上游源码和原始数据的使用仍遵循各自条款。
