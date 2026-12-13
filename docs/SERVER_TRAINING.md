# 上传服务器后的执行顺序

> 2026-12-07补充：若使用U盘迁移到Windows/2080电脑，优先按USB_TRAINING_CHECKLIST.md执行。该包提供固定WSL兼容栈及官方mamba_compat源码；本文件保留原服务器/原Mamba快照路线，不应把两套安装步骤混在同一环境。

本地训练前交付已备齐。下面命令从服务器上的 `performance-study` 根目录执行；服务器地址、路径、驱动/GPU尚未确定，因此不写死SSH连接或CUDA安装版本。真实数据未在本机训练。

## 1. 上传与环境

将 `dist/chiller-pretraining-20261204.zip` 上传并解压。包内包含 `performance-study/`（代码、已准备数据、划分、证据）及 `mamba/`（固定官方提交的源码）。原始xls与整份报告PDF不在上传包中，直接训练不需要再次读取它们；从原始数据重建时另传自己的原始数据目录。

```bash
unzip chiller-pretraining-20261204.zip -d chiller-work
cd chiller-work/performance-study
python scripts/verify_bundle.py ..
nvidia-smi
nvcc --version
python --version
```

建议使用独立Linux环境、Python3.11或3.12。先根据实际驱动、GPU和CUDA工具链从[PyTorch官方安装页](https://pytorch.org/get-started/locally/)选择兼容CUDA版PyTorch。当前无法预先锁定这组版本。项目要求Python>=3.10，不代表任意Python/Torch/Mamba版本组合都可用。

```bash
# 先完成服务器对应的CUDA版PyTorch安装，再执行：
python -m pip install -e '.[data,training,test]'
python -m pip install packaging ninja wheel setuptools
cd ../mamba
MAMBA_KEEP_CUDA_BUILD=TRUE MAMBA_FORCE_BUILD=TRUE python -m pip install . --no-build-isolation
cd ../performance-study
```

以上Mamba命令针对固定提交 `e9594ce1c732d97440f0332fdc43170a2294dbfa`。该提交默认不构建Mamba-1所需的selective_scan_cuda，因此显式启用；FORCE_BUILD确保使用打包的源码构建，需nvcc。其setup.py还要求triton>=3.5等依赖，必须与所选PyTorch兼容；服务器确定后核验并锁定，不使用Windows CPU依赖清单冒充CUDA锁文件。[固定上游安装说明](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/README.md)

## 2. 先通过预检

```bash
bash server/preflight.sh
```

它记录环境、pip依赖一致性、CPU合成回归、真实数据五套划分验收、官方Mamba-1 CUDA前后向和各变体包装检查，并保存服务器依赖锁。合成检查不产生正式模型效果。任一步失败先保留错误日志并修复，再训练；没有自动降级为伪Mamba。

服务器正式训练前需确认这里无失败或缺包跳过；本地CPU测试不能代替此步骤。预检输出在 `artifacts/protocol/`。

## 3. 第一批开发训练：先S1_1

```bash
python scripts/make_campaign.py --phase development --splits S1_1 --models M00 M01 M02 M03 M04 M05 M06 M07 M08 M09 --output artifacts/protocol/dev_S1_1.json
python scripts/run_campaign.py artifacts/protocol/dev_S1_1.json --dry-run
python scripts/run_campaign.py artifacts/protocol/dev_S1_1.json
python scripts/aggregate_results.py --manifest artifacts/protocol/dev_S1_1.json --role V --output results/dev_S1_1_summary
```

该任务清单顺序运行，全部只评价V。首批先查看损失、梯度/检查点状态、组级误差和输入可预测性，再决定是否扩大开发搜索。单模型入口示例：

```bash
python run.py train --dataset artifacts/data/dataset_v1 --split artifacts/splits/v1/S1_1 --config configs/train_development.json --model M09 --seed 17 --run-id dev_S1_1_M09_candidate02 --device cuda
```

额外候选配置复制为新JSON，用新run-id，保持开发seed17；最多12个完整系统配置。候选配置须同时包含两阶段设置，不把参考搜索隐藏到预算之外。不覆盖旧结果。需要调整batch等配置应计为新候选。

S1_1开发检查合理后，对其余四套划分生成开发清单（用新的输出文件）：

```bash
python scripts/make_campaign.py --phase development --splits S1_2 S1_3 S2_I S2_E --models M00 M01 M02 M03 M04 M05 M06 M07 M08 M09 --output artifacts/protocol/dev_remaining.json
python scripts/run_campaign.py artifacts/protocol/dev_remaining.json
```

## 4. 只用V冻结配置

每个划分执行下面步骤，示例为S1_1。选优脚本仅查看完成的development、100%训练预算和V指标：

```bash
python scripts/select_configs.py --split S1_1 --models M00 M01 M02 M03 M04 M05 M06 M07 M08 M09
python scripts/freeze_paired.py --full-config configs/frozen/S1_1/M09.json
```

这会生成每模型的冻结配置，并从选定M09派生A01/A03/A05/A06/A07/A08/A09固定配置。关键消融不再独立调物理参考。人工保留V比较记录；不依据E替换“最强传统基线”。所有正式配置及决定必须在该批正式E评价前冻结。

对其他split重复。冻结文件、模型代码和数据身份会在formal启动时检查；改代码或超参数后不能沿用旧验证分数，必须重新进行相应开发验证。确定性的M01只运行seed17；其他完整模型正式seed17/42/2026。

## 5. 正式主实验与核心消融

以下示例完整执行一个划分，之后可将 `--splits` 扩展为全部五套。

```bash
python scripts/make_campaign.py --phase formal --splits S1_1 --models M00 M01 M02 M03 M04 M05 M06 M07 M08 M09 A01 A03 A05 A06 A07 --output artifacts/protocol/formal_S1_1.json
python scripts/run_campaign.py artifacts/protocol/formal_S1_1.json --dry-run
python scripts/run_campaign.py artifacts/protocol/formal_S1_1.json
python scripts/aggregate_results.py --manifest artifacts/protocol/formal_S1_1.json --role E --output results/formal_S1_1_summary
```

清单先执行M09，再执行需要其参考的消融。A02自动复用A01检查点，A04自动复用M09/reference.pt；不额外训练。formal每个模型训练完成后才评价E。失败会停止队列，日志位于results/campaign_logs；修复后使用新的run-id和清单，保留原失败记录，不盲目覆盖或自动重试。

## 6. 少数据与效率：主实验之后

B3预先选S1_1。用V决定最强传统模型与最强普通时序基线，登记选择后替换下面示例中的M03/M08；M09和M05固定保留。此时沿用冻结超参数，但25%/50%的参考与预处理全部从对应子集重拟合。100%复用主实验，不重复计权。

```bash
python scripts/make_campaign.py --phase limited --splits S1_1 --models M09 M03 M05 M08 --output artifacts/protocol/limited_S1_1.json
python scripts/run_campaign.py artifacts/protocol/limited_S1_1.json
python scripts/aggregate_results.py --manifest artifacts/protocol/limited_S1_1.json --role E --output results/limited_S1_1_summary
python scripts/benchmark_inference.py --run results/runs/formal_S1_1_M09_s17_f1.0_u101 --dataset artifacts/data/dataset_v1 --split artifacts/splits/v1/S1_1 --device cuda --output results/M09_inference_cost.json
```

测速含预热、重复测量与GPU同步，报告batch1/128；不含数据装载、窗口构建和CPU→GPU传输。A08/A09及敏感性实验按主结果需要再开展，不默认增加所有组合。

## 7. 训练完成后带回什么

完整保留 `results/`、`configs/frozen/`、`artifacts/protocol/`（含campaign、进度、服务器环境锁）及使用的项目源码。之后基于逐行预测开展配对工况统计、正式图表、结果到主张审核与论文；简单summary.csv不代替这一步。

本次本地交付不会自动连接服务器、租GPU或运行任何真实训练。
