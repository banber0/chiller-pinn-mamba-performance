# 2026-12-07 USB训练包交付记录

本次完成训练前的Windows迁移准备。用户已确认目标电脑为Windows、2080、32GB显存，且可联网安装依赖。目标机暂未连接，实际型号、可用显存和软件环境需到机器上记录。

## 本次新增

- WSL2 Ubuntu22.04操作清单、CUDA12.4工具链与独立Python环境安装脚本。
- 官方Mamba v2.2.6.post3固定兼容配置；同时保留原始官方源码快照，版本差异有记录。
- 首日S1_1开发入口；候选配置生成、带tag的运行队列、逐轮日志、仅V的调参表与调参记录模板。
- 配置冻结时检查当前代码身份；V选优时排除旧代码/数据/划分结果。
- 原始数据、项目打包、逐文件SHA256校验，以及训练结束后的结果导出脚本。
- 从安装到五套划分、正式三种子、消融、少数据、效率、统计、图表与论文终检的完整后续清单。

## 数据交付范围

原电脑Chiller Data目录全部73个文件，185259379字节，连同两份原始技术报告均随包归档。“全部”指当前本地数据目录，不表示收集了RP-1043所有发布版本。

正常性能训练v1继续使用normal/normal1/normal2，15573原始行、3510个共同有效预测时刻与五套固定划分。故障和干预数据完整保存，但不混入已登记正常数据。near normal1.xls的已知读取问题保持原样并保留排除记录。

## 已完成验证

| 检查 | 结果 | 证据 |
|---|---|---|
| CPU合成回归及新增迁移流程 | 23项通过，0失败/错误/跳过 | artifacts/protocol/usb_tests_20261207.json及.log |
| 五套划分、来源隔离、T独占预处理、嵌套预算 | 全部通过 | artifacts/protocol/usb_data_checks_20261207.json |
| 候选包解压校验 | 392个文件SHA256通过 | artifacts/protocol/usb_portability_20261207.json |
| 原始文件完整性 | 73个文件大小及哈希一致 | artifacts/protocol/usb_raw_manifest.json |
| 仅从包内原始文件重建 | 15573×29数据、81×13区间表逐值一致，配置/来源记录一致 | artifacts/protocol/usb_portability_20261207.json |
| Bash/PowerShell脚本 | 语法检查通过，未执行系统安装 | 本次交付日志 |
| 依赖版本 | 17个固定依赖版本的公开元数据存在 | artifacts/protocol/usb_dependency_metadata.json |
| 结果导出 | 隔离测试包136个文件，清单校验通过 | 本次交付日志 |
| 新上下文代码复核 | 未发现确定性阻塞项 | refine-logs/USB_RELEASE_REVIEW_20261207.md |

候选包验证之后只增加交付报告；最终ZIP的文件数、字节数、SHA256及清单验收另存于dist/chiller-usb-20261207.verification.json。最终包SHA256另见同名.zip.sha256；不要用候选包哈希核对最终包。

## 尚未完成

目标机器环境安装和GPU验收、真实训练、正式实验结果、统计推断、图表及论文。当前CPU测试不证明目标CUDA算子可运行，也不证明任何方法效果。包内没有伪造的训练结果。

进入目标机后，先读USB_TRAINING_CHECKLIST.md并执行preflight.sh；通过后再运行first_day.sh。首次安装需要网络，项目包不包含预装WSL系统、CUDA安装包或全部Python wheels。
