# 换电脑训练：从U盘到论文的执行清单

版本：2026-12-07。目标：用户确认的Windows电脑、RTX 2080、32GB显存；显卡身份与可用显存到机器上用nvidia-smi记录。本项目默认约1.16万参数、L=32，硬件容量预期足够，仍须用目标机实际CUDA检查证明可运行。代码和数据已装入包，环境依赖首次安装需要联网。

原研究方案RESEARCH_PLAN.md决定研究任务；本文决定本次迁移包的操作顺序。当前统一使用本文的环境与训练流程；原生Linux平台差异见SERVER_TRAINING.md，旧安装路线已移除。目标机尚未安装/验收，不能把安装命令视为已经成功。

## A. 出发前：U盘上带什么

- [ ] 拷贝 `chiller-usb-20261207.zip` 及同名 `.sha256` 校验文件。
- [ ] 保存此清单和START_HERE.md。U盘只是传输介质，训练前复制到目标电脑磁盘。
- [ ] 目标电脑可以联网，并有安装WSL/软件所需权限。建议系统磁盘或WSL所在盘至少预留40GB，用于Ubuntu、CUDA、Python依赖和编译缓存；原始数据约185MB。
- [ ] 确认明天的首要目标：安装环境、通过预检、完成S1_1第一轮开发。正式实验在V选优后开展，不要求一天内完成全部实验。

包内容：完整项目、准备数据、5套划分、当前本地数据根目录全部73个原始文件、原始说明、官方Mamba源码两份固定快照、操作清单、调参模板和结果导出脚本。模型从头训练，无需额外下载预训练权重。

## B. 目标Windows：解压与机器检查

把zip复制到例如 `D:\chiller-usb-20261207.zip`，在资源管理器解压到 `D:\chiller-usb`，确保里面直接有performance-study、raw_data、mamba、mamba_compat等目录。

PowerShell（普通权限即可做读取检查）：

```powershell
Get-FileHash -Algorithm SHA256 'D:\chiller-usb-20261207.zip'
Set-Location -LiteralPath 'D:\chiller-usb\performance-study'
powershell -ExecutionPolicy Bypass -File .\server\check_windows.ps1
```

- [ ] 哈希与随包.sha256相同。
- [ ] nvidia-smi显示实际GPU名称、memory.total、memory.free和驱动。以这里的专用显存为准；多个GPU的合计显存不会自动合成一张卡。
- [ ] 记录Windows版本、系统RAM和剩余磁盘。接通电源，训练期间关闭自动睡眠，保持散热；不改变网络安全配置。

## C. 安装WSL2 Ubuntu 22.04

完整Mamba使用Ubuntu Linux环境运行。管理员PowerShell：

```powershell
wsl --update
wsl --install -d Ubuntu-22.04
```

若系统提示，重启；首次打开Ubuntu创建用户名和密码。已有Ubuntu-22.04时不要重复安装。运行 `wsl --list --verbose` 确认目标Ubuntu版本为2；需要时使用 `wsl --set-version Ubuntu-22.04 2`。WSL安装在非系统盘可按微软 `--location` 说明选择路径，不将项目放在docker-desktop内部发行版中。[微软WSL安装](https://learn.microsoft.com/windows/wsl/install)、[命令说明](https://learn.microsoft.com/en-us/windows/wsl/basic-commands)

打开Ubuntu终端：

```bash
nvidia-smi
cp -a /mnt/d/chiller-usb "$HOME/chiller-usb"
cd "$HOME/chiller-usb/performance-study"
python3 scripts/verify_bundle.py ..
```

上例D盘对应/mnt/d；按实际盘符修改。若HOME下已有chiller-usb，使用新的目录名，避免复制出嵌套目录。Linux文件系统内编译/运行通常更合适。

- [ ] WSL中nvidia-smi正常。失败时先更新Windows NVIDIA驱动/WSL并重新检查。
- [ ] bundle校验全部通过。这一步在修改配置前执行；改过文件后校验失败会如实指出变更，不应删除校验记录掩盖修改。

## D. CUDA工具链与独立Python环境

安装Ubuntu基础工具：

```bash
sudo apt-get update
sudo apt-get install -y python3.10 python3.10-venv python3.10-dev build-essential git wget ca-certificates unzip tmux
```

本包的兼容安装配置采用Python3.10、PyTorch2.6.0 CUDA12.4、官方Mamba2.2.6.post3。选此固定版本是为了使用较简单的Mamba-1依赖；Mamba-1的mamba_simple.py与原源码快照逐字节相同，整包和算子接口并非完全相同。版本区别已登记于configs/upstream_sources.json。所有正式比较统一使用同一环境，不在中途升级Mamba/Torch。

**WSL内若没有CUDA12.4编译工具链，执行下面工具链安装。只安装toolkit，不安装Linux显卡驱动：**

```bash
mkdir -p "$HOME/chiller-installers"
cd "$HOME/chiller-installers"
wget -O cuda-keyring_1.1-1_all.deb https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
sudo apt-get install -y cuda-toolkit-12-4
cd "$HOME/chiller-usb/performance-study"
/usr/local/cuda-12.4/bin/nvcc --version
```

已存在其他CUDA版本时保留它；安装脚本明确指向12.4。nvidia-smi中的“CUDA Version”表示驱动支持上限，不等于已安装的nvcc版本。WSL使用Windows显卡驱动，不能执行安装Linux显示驱动的cuda-drivers或完整cuda元包。[NVIDIA WSL说明](https://docs.nvidia.com/cuda/archive/12.4.1/wsl-user-guide/index.html)

建立项目专用环境并从随包源码编译Mamba：

```bash
cd "$HOME/chiller-usb/performance-study"
set -o pipefail
bash server/install_wsl_env.sh 2>&1 | tee "artifacts/protocol/install-wsl-$(date +%Y%m%d-%H%M%S).log"
source .venv-wsl2080/bin/activate
```

它不启动训练；MAX_JOBS默认2以降低编译内存压力，内存紧张可在命令前设MAX_JOBS=1。初次编译可能较慢。若环境已存在脚本会停止，避免覆盖；先查看artifacts/protocol/install-wsl-*.log，修复问题后指定新目录，例如 `CHILLER_ENV_PATH="$PWD/.venv-wsl2080-r2" bash server/install_wsl_env.sh`，随后激活该新目录。不要无目的循环重装。

本配置未安装可选causal-conv1d，使用官方Mamba-1自带的PyTorch卷积路径与CUDA selective scan，不是另写的替代骨干。若未来启用该优化，需重新验收并对正式比较统一记录。PyTorch安装来源为[官方历史版本页](https://pytorch.org/get-started/previous-versions/)。Linux原生Ubuntu22.04也可使用此Python安装脚本，但CUDA仓库应选本机发行版而非wsl-ubuntu；已有兼容toolkit时跳过工具链安装。

## E. 环境验收：通过以后再训练

```bash
cd "$HOME/chiller-usb/performance-study"
source .venv-wsl2080/bin/activate
set -o pipefail
bash server/preflight.sh 2>&1 | tee "artifacts/protocol/preflight-target-$(date +%Y%m%d-%H%M%S).log"
```

- [ ] pip check无依赖冲突；XGBoost、Excel读取器、CUDA PyTorch均可导入。
- [ ] 合成回归无失败、无跳过。
- [ ] 五套真实数据划分验证PASS。
- [ ] 官方Mamba与M07/M08/M09/A01/A03/A05/A06/A08/A09包装的CUDA前向/反向通过。
- [ ] 记录环境版本锁、实际显卡、参数量、检查日志。P015在目标机的CUDA部分此时才算完成。

任一步失败，看FAQ和日志，不直接开始整批训练。全部PASS仍不是模型效果证明。

## F. 首轮开发：只运行S1_1，seed17，只看V

可选用tmux保持终端会话：`tmux new -s chiller`。按Ctrl+B再按D分离；`tmux attach -t chiller`重新进入。tmux不能防止Windows睡眠或关机。

```bash
source .venv-wsl2080/bin/activate
bash server/first_day.sh day1
```

该脚本顺序执行M00—M09，采用默认200轮上限/20轮早停，不根据32GB显存自动增加batch；输入窗口和调参预算仍按研究计划。保存：

- 每次训练的config.json、environment.json、train_log.csv、train_progress.jsonl、runtime.json、checkpoint及V预测。
- M09的reference.pt和冻结检查记录。
- `results/day1_development.csv` 供Excel查看；M00为温度单任务，不能用它的空三输出分数排主榜。

观察进度（另开Ubuntu终端、进入同项目目录）：

```bash
tail -f results/campaign_logs/day1_development_S1_1_M09_s17_f1.0_u101.log
nvidia-smi
```

- [ ] M00—M09均COMPLETE，V输出齐全。
- [ ] 损失有限、早停有记录、模型确实学习；核对各指标量纲及异常预测。
- [ ] 不把首轮最高V分数直接当最终论文结论；也不因完整方法未领先而删去强基线。

## G. 调整→重训→记录：每次只回答一个问题

一次新候选示例：仅将学习率改为0.0003，保留原配置：

```bash
python scripts/new_candidate.py --output configs/candidates/c01.json --set learning_rate=0.0003
python scripts/make_campaign.py --phase development --splits S1_1 --models M04 M05 M06 M07 M08 M09 --config configs/candidates/c01.json --tag c01 --output artifacts/protocol/c01_S1_1.json
python scripts/run_campaign.py artifacts/protocol/c01_S1_1.json --dry-run
python scripts/run_campaign.py artifacts/protocol/c01_S1_1.json
python scripts/development_report.py --output results/tuning_after_c01.csv
```

每次使用新候选文件、tag和输出文件；不要覆盖旧结果。CLI配置与队列通过命令参数衔接，手工编辑JSON也要保留副本。开发seed固定17，**每个模型/划分/数据预算最多12个完整配置**。失败尝试可能已占预算，应保留并注明原因。不要通过换run-root重置预算。

建议按下列顺序选择少量候选，避免全网格组合：

| 优先级 | 要检查的问题 | 可调范围/建议 | 保持固定 |
|---|---|---|---|
| 1 | 明显欠拟合/震荡 | learning_rate 0.0003/0.001/0.003 | 数据、seed、窗口与网络规模 |
| 2 | 早停过早 | max_epochs 200或400，patience20或40 | 对相关对照提供相同预算；最终配置需计入搜索 |
| 3 | 物理约束过弱/过强 | lambda_energy、lambda_raw、lambda_bounds在0.01/0.1/1中有针对性选少量组合 | 每次注明改变哪个项；M09两阶段合计预算 |
| 4 | 历史长度 | window_length16/32/64 | 共用64窗可用目标集；M03/M06/M07/M08同信息比较 |
| 5 | 传统强基线 | XGB depth3/5、estimators300/600；Ridge alpha0.1/1/10 | 同样V选优，不为完整方法特别增加搜索次数 |
| 6 | 资源不足 | batch128→64→32，cpu_threads4→2 | 作为新配置登记；不删样本、不减公平目标集合 |

初轮不调width/d_state/expand/lstm_width/a03_d_state，避免破坏A03/A07参数量匹配。确有必要时重新计算匹配规模、更新方法协议后统一开展。epsilon的定义和准稳态筛选不依据E或当前候选精度调整。

每次填写 `docs/TUNING_LOG_TEMPLATE.csv` 的副本：修改原因、参数、run/tag、V分数、是否失败、后续决定。V分数不同于正式首要P-RMSE；统一选择依据是三输出标准化误差按组平均。M00单独用温度指标。

**停止开发的条件**：实现检查通过、合理候选已比较、达到预算或V改善有限；不能无限调到M09“必须赢”为止。E在本阶段不可访问。

## H. 扩展到五套划分并冻结

S1_1确认流程合理后，对S1_2/S1_3/S2_I/S2_E分别开展同样的V开发。先给出起点，再在各自预算内做必要候选：

```bash
python scripts/make_campaign.py --phase development --splits S1_2 S1_3 S2_I S2_E --models M00 M01 M02 M03 M04 M05 M06 M07 M08 M09 --tag day1 --output artifacts/protocol/day1_remaining.json
python scripts/run_campaign.py artifacts/protocol/day1_remaining.json
```

每个划分冻结已完成的最佳V候选；以下循环只选优和写配置，不训练或评价E：

```bash
for split in S1_1 S1_2 S1_3 S2_I S2_E; do
  python scripts/select_configs.py --split "$split" --models M00 M01 M02 M03 M04 M05 M06 M07 M08 M09
  python scripts/freeze_paired.py --full-config "configs/frozen/$split/M09.json"
done
```

- [ ] 保存V选优表、传统最强模型与普通时序物理基线选择依据。
- [ ] 配对消融配置从M09派生，关键消融不独立筛选另一个PINN参考。
- [ ] 所有正式模型的配置、代码和环境在看E前固定。冻结后若发现实现错误，保留旧记录并开新协议重跑受影响比较；不只重跑不喜欢的测试结果。

## I. B1+B2正式实验：主表及决定性消融

建议按split分批，便于观察完成情况。S1_1示例：

```bash
python scripts/make_campaign.py --phase formal --splits S1_1 --models M00 M01 M02 M03 M04 M05 M06 M07 M08 M09 A01 A03 A05 A06 A07 --output artifacts/protocol/formal_S1_1.json
python scripts/run_campaign.py artifacts/protocol/formal_S1_1.json --dry-run
python scripts/run_campaign.py artifacts/protocol/formal_S1_1.json
python scripts/aggregate_results.py --manifest artifacts/protocol/formal_S1_1.json --role E --output results/formal_S1_1_summary
```

同样执行其他四套split。每套41次训练：M00/M01各1次、其余8个主模型×3种子、5个新增消融×3种子；另有A02/A04各3次纯推理。完整5套最多205次训练，不含开发与B3。运行时间等第一套实测runtime后再估算，不预报固定小时数。

自动顺序：先完成M09，再执行复用其reference.pt的A01/A05/A06/A07；A03独立训练。A02使用A01最终检查点做后处理，A04直接使用M09参考，均不额外训练。seed=17/42/2026；M01确定性仅seed17。全部计算包括参考阶段，不只报修正阶段耗时。

- [ ] 各run状态COMPLETE，raw/final逐行预测和group指标齐全。
- [ ] 相容层实际触发与raw超限区分；非正功率、无效COP或非有限值不被静默删除。
- [ ] 汇总显示预期/已完成/有效种子数；空值保持空值，不改成0或只平均成功种子。

队列可重新执行同一个manifest，已经标记COMPLETE的命令会跳过；已失败/中断的命令会停止并要求处理。它不是epoch级断点续训。修复后保留旧目录，为受影响训练创建新tag/manifest并从头运行。若训练已完成而仅E评价中断，可用独立predict命令写入新的输出目录重放，先记录失败原因，不覆盖原产物；正式汇总需使用对应的新清单或审核后明确选择重放结果。

## J. B3有限数据与必要补充

主协议预先指定S1_1。用V选择最强传统模型和最强普通时序基线，连同M05、M09共4个系统。下面M03/M08只是已选模型的填写示例，运行前以V记录替换：

```bash
python scripts/make_campaign.py --phase limited --splits S1_1 --models M09 M03 M05 M08 --output artifacts/protocol/limited_S1_1.json
python scripts/run_campaign.py artifacts/protocol/limited_S1_1.json
python scripts/aggregate_results.py --manifest artifacts/protocol/limited_S1_1.json --role E --output results/limited_S1_1_summary
```

25%/50%按完整工况组、3抽样种子101/202/303、3训练种子；四个非确定性系统为72次新增训练。若选择M01则不重复无意义训练种子。100%复用B1，不因3个抽样重复计权。每个预算重新拟合尺度、epsilon和参考。

A08/A09：核心结果明确后，按具体机制问题追加。可沿用已生成的冻结配置；A09需要对应M09正式参考。窗口/物理权重敏感性若已经看过E再提出，明确列为探索性补充，不能伪装成预登记验证。

## K. 效率、统计、图表和论文后续清单

- [ ] P013：用runtime汇总总训练时间、参考时间、参数量、GPU峰值；同一设备/环境测速各比较模型。
- [ ] 运行推理测速示例（不同模型换run路径和output）：

```bash
python scripts/benchmark_inference.py --run results/runs/formal_S1_1_M09_s17_f1.0_u101 --dataset artifacts/data/dataset_v1 --split artifacts/splits/v1/S1_1 --device cuda --output results/M09_cost.json
```

- [ ] 按试验/工况配对统计；按原名义负荷、入口温度、设定温度分层；种子与工况抽样波动分开，不把重叠窗口当独立样本。
- [ ] T1数据表、T2模型/信息/预算表、T3主结果、T4消融、T5有限数据、T6效率表。
- [ ] F1任务/数据流程、F2模型结构、F3保留运行曲线、F4逐工况误差、F5支持范围与误差、F6机制、F7少数据曲线；保留所有原始绘图表。
- [ ] P017：逐行预测、参考复用、冻结配置、来源隔离与无效样本审计。
- [ ] P018：按原计划两项主张C1/C2判断。若A02/A03相当则收缩接口机制主张；A05/A06相当则不主张历史顺序收益；A07相当则不主张Mamba骨干优越；少数据无优势则删去对应部分。
- [ ] P019：先按真实证据写论文大纲，再写实验/方法/相关工作/引言和摘要；不能把预期提升填进表格。
- [ ] P020：数字、引文、图表来源、实验复现终检；最接近论文全文和最新文献再核查。

这些训练后任务的研究分析尚未在本包中自动完成，需真实结果返回后继续。

## L. 每个阶段结束：导出、备份、带回

在没有训练/写文件进行时执行；下面文件名可按实际日期更换：

```bash
python scripts/export_results.py --output exports/chiller-return-day1.zip
cp exports/chiller-return-day1.zip /mnt/d/
cp exports/chiller-return-day1.zip.sha256 /mnt/d/
```

导出包含结果、检查点、候选/冻结配置、队列进度、环境锁、日志、源代码及准备数据。再从Windows把zip和校验文件拷贝到U盘。保留原始USB项目包作为原始数据和上游源码备份。U盘空间不足时优先保留全部检查点、逐行预测和日志，不能只带summary表。

本次交付仅准备项目与数据；目标机安装、GPU验收、真实训练均待你明天执行。
