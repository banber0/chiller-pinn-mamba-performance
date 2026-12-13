# 训练与迁移常见问题

| 现象 | 先看什么 | 处理 |
|---|---|---|
| Windows能看到GPU，Ubuntu不能 | WSL是否2、Windows NVIDIA驱动、wsl --update | 修复GPU透传后再安装模型；WSL内不装Linux显卡驱动 |
| 找不到nvcc | /usr/local/cuda-12.4/bin/nvcc --version | PyTorch自带运行库不等于编译工具链；按WSL步骤装toolkit12.4 |
| mamba_ssm/selective_scan_cuda导入失败 | pip show mamba-ssm、安装完整日志、当前Python路径 | 激活专用环境，核查版本和编译是否完成；不要用CPU假实现绕过 |
| 编译进程被Killed/内存不足 | 系统RAM、swap、MAX_JOBS | 关闭无关程序，MAX_JOBS降为1，在新环境/保留日志后重试；不等同GPU显存不足 |
| no kernel image / unsupported architecture | nvidia-smi和torch.cuda.get_device_capability() | 记录真实GPU；预设配置针对Turing等CUDA12.4支持的GPU，若机器不是2080则重新选择对应栈 |
| pip依赖冲突 | pip check、是否混用Conda/venv | 在独立环境按固定顺序安装；不要对运行中的正式环境升级包 |
| 运行输出很久不变化 | campaign_logs日志、train_progress.jsonl、nvidia-smi | Mamba初次初始化/编译有开销；查看实际进程，避免重复启动相同清单 |
| CUDA OOM | 当前空闲显存和同时运行任务 | 一次跑一个任务；开发阶段将batch改小并新建候选；不删除样本 |
| 目录已存在/输出已存在 | manifest和run_id是否重复 | 完成任务用原manifest跳过；新候选用新tag；不删旧结果掩盖失败 |
| 中断后重跑提示RUNNING/FAILED | progress.json、run_status、最后错误 | 队列只跳过完整完成的命令，没有epoch续训；保留旧记录，新tag重新运行受影响任务 |
| 达到12配置预算 | development_budget.json | 停止增加搜索或正式修改协议并登记；不能另建run-root绕开限制 |
| formal要求FROZEN | 是否先完成V开发和select_configs | 按清单冻结；不手工把status改成FROZEN |
| paired reference mismatch | 对应M09是否同split/seed/预算/配置/tag | 核心消融用freeze_paired并引用同批M09；不要拿独立M05作A04 |
| code/data identity mismatch | 是否改过src/数据/划分，或混用旧运行 | 使用记录的原版本重放；真正修复实现后新协议验证/冻结，不能删身份检查 |
| COP/R²为空 | 无效功率、常数观测组、缺失种子 | 查看失效比例和conditional_n；空值有明确含义，不直接填0 |
| 多次V候选不能放一个seed均值表 | 调参时同seed存在多个配置 | 使用development_report查看候选；aggregate_results仅汇总明确单一campaign |
| 构建新数据与旧数据哈希不同 | gzip压缩头/依赖版本、实际数值和来源行 | 重建验证用新目录并比较内容；训练优先用随包冻结数据，不手工重写旧hash |

发生新错误时至少带回：完整日志最后100行、run_status.json、config.json、environment.json、相关manifest及其progress文件。不要只截图“训练失败”。
