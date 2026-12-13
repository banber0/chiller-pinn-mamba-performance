# 明天训练先读这里

此包用于Windows电脑，通过WSL2 Ubuntu运行完整PINN–Mamba项目。目标为你确认的2080、32GB显存；到机器后读取nvidia-smi核实并保存环境。显存容量预期充足，目标机CUDA兼容性尚待检查。

**第一份操作文档：`performance-study/docs/USB_TRAINING_CHECKLIST.md`。** 包含安装、每阶段命令、调参循环、停止标准、正式训练、少数据、统计/论文和备份清单。

包已包含完整代码、可直接训练的数据、固定划分、你本地Chiller Data目录全部73个原始文件、两份原数据报告与官方Mamba源码。首次环境安装需要联网；没有打包一个已安装的Windows/WSL系统或CUDA环境。

按顺序做：

1. 把zip复制到电脑磁盘再解压，核对.sha256；不要在U盘上训练。
2. 运行performance-study/server/check_windows.ps1记录机器信息。
3. 按清单安装Ubuntu22.04/WSL2、CUDA12.4工具链。
4. 把整个解压目录复制进Ubuntu用户目录，运行verify_bundle.py。
5. 在performance-study下运行 `bash server/install_wsl_env.sh`。
6. 激活环境，运行 `bash server/preflight.sh`；必须实际通过后再训练。
7. 执行 `bash server/first_day.sh day1` 开始S1_1首轮开发，仅T/V。
8. 查看results/day1_development.csv，再按候选配置流程调整；每模型/划分最多12个完整开发配置。
9. 五套划分分别V选优、冻结，再做正式三种子及消融；最后少数据与效率。
10. 用scripts/export_results.py带回结果包，随后继续统计图表和论文。

目录说明：

- performance-study/：实际运行项目。
- raw_data/ChillerData/：原始数据完整副本；不自动把故障/后期干预数据纳入正常性能训练。
- source_reports/：单位、状态码、原工况和稳态摘要来源报告。
- mamba_compat/：本次推荐安装的官方v2.2.6.post3源码。
- mamba/：原e9594ce官方快照，保留追溯；不要在同一个环境里同时安装两份。
- bundle_manifest.json：逐文件校验清单。

其他文档：TRAINING_FAQ.md、DATA_PORTABILITY.md、TUNING_LOG_TEMPLATE.csv、TARGET_ENVIRONMENT.md、RESEARCH_PLAN.md。

本包没有真实模型训练结果。日期2026-12-07。
