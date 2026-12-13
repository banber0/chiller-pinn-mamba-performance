# 冷机性能研究：PINN参考 + Mamba历史修正

**2026-12-07 U盘迁移版：优先阅读 [换电脑训练完整清单](docs/USB_TRAINING_CHECKLIST.md)。** 新包带完整本地原始数据，支持Windows→WSL2训练、候选配置与运行编号、训练进度记录和结果导出。针对2080准备的固定兼容安装配置位于configs/env_wsl2080.json，目标机CUDA验收仍待执行；它与下方原服务器安装路线使用不同Mamba包版本，请选择并固定一套环境。

代码位置：`G:\pinn_mamba\performance-study`。本项目用于服务器训练；本地已经完成数据准备和可在CPU上执行的实现验证，尚无真实模型训练结果。

**从这里继续：阅读 `docs/SERVER_TRAINING.md`，上传 `dist/` 中的压缩包，先在服务器执行环境预检，再开始开发训练。** 服务器地址、GPU及CUDA版本之后确定。

## 已实现

- 18份候选正常试验的来源决策，纳入原说明指定的normal、normal1、normal2重复对照。
- 15,573条原始行转为统一工程单位，保留原Excel行与排除原因；3,510个共同有效预测时刻。
- 五套固定T/V/E划分：三套整试验留出、S2-I整工况留出、S2-E高冷凝入口温度留出。
- M00–M09全部基线/完整方法及A01–A09消融入口；A02/A04复用检查点。
- 训练独占标准化、经验能量容差、两阶段冻结参考、可微相容层。
- V选优、正式配置冻结、三种子任务清单、少数据嵌套预算、逐行预测和分组评价。
- 检查点重放、失效预测统计、显式任务清单汇总、推理测速脚本。

输入为当前及过去的五个工况量 `[TEI, TCI, TWE_set, m_e, m_c]`；预测 `[P, TEO, TCO]`。历史窗口不含目标值。Qe/Qc/COP从预测值计算。

## 项目结构

```text
performance-study/
  configs/data_v1.json          # 数据协议
  configs/train_development.json # 开发起点，尚未V选优
  configs/frozen/               # 服务器开发完成后产生
  src/chiller/
    data/                      # 原始读取、SI转换、连续段、划分、窗口
    models/                    # MLP、官方Mamba-1、LSTM与两阶段模型
    physics/                   # 热量、能量残差、软损失、可微相容层
    training/                  # 训练、检查点、配对参考、冻结与独立推理
    evaluation/                # 逐行/逐工况/整体指标与失效统计
  scripts/                     # 验收、任务清单、选优、汇总、测速、打包
  server/preflight.sh          # 服务器环境及合成实现检查
  tests/                       # 合成数值和端到端回归检查
  artifacts/data/dataset_v1/   # 可直接用于训练的准备数据
  artifacts/splits/v1/         # 五套固定划分与嵌套子集
  artifacts/protocol/          # 数据与实现验收证据
  results/runs/                # 服务器真实训练产物（当前为空）
  docs/                       # 计划快照、数据决策、运行手册、进度
```

`G:\pinn_mamba\mamba`、`PINNs`原仓库保留。Mamba使用官方Mamba-1模块；原PINNs仓库为历史参考，本项目的代数热平衡模型用PyTorch实现。

## 先看这几份文档

1. `docs/BUILD_STATUS.md`：逐项完成情况与尚待服务器验证的部分。
2. `docs/DATA_DECISIONS.md`：数据、单位、准稳态和划分决策。
3. `docs/SERVER_TRAINING.md`：上传、安装、预检、训练、冻结、评价的完整命令。
4. `docs/IMPLEMENTATION.md`：模型对应关系、参数规模与配对消融。
5. `docs/RESEARCH_CONTRACT.md`：待验证主张及评价边界。
6. `docs/RESEARCH_PLAN.md`：原方案快照；其历史TODO以当前进度表为准。

## 快速检查

在安装好依赖的环境中，从项目根目录执行：

```bash
python run.py --help
python -m unittest discover -s tests -v
python scripts/verify_pretraining.py --dataset artifacts/data/dataset_v1 --splits artifacts/splits/v1 --output artifacts/protocol/check_again.json
```

Windows CPU测试不验证Mamba CUDA内核。服务器执行 `bash server/preflight.sh` 后才能确认官方Mamba训练环境可用。

正式训练需要V选定的冻结配置；开发运行不能评价E。更改代码或冻结超参数后必须重新验证和选择，不能沿用旧配置的验证分数。所有输出目录使用新名称，避免覆盖历史结果。

早期的 `configs/*.draft.json` 和 `model_starting_points.json` 仅保留历史，不参与当前入口；有效配置是 `data_v1.json` 与 `train_development.json`。
