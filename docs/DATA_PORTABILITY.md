# 数据完整性、训练范围与重建

本包把当前本地 `Chiller Data` 根目录全部73个文件原样放在 `../raw_data/ChillerData/`，共185,259,379字节。包括Benchmark Tests的18份候选记录、原始说明，以及目录内各类故障/干预试验。此处“完整”指本地该目录的完整副本，不声称覆盖RP-1043所有历史发布附件。

直接训练所需数据已在 `artifacts/data/dataset_v1` 与 `artifacts/splits/v1`，不用改成原电脑G/H盘路径。训练读取这些相对路径。包内还附两份原报告，单位和工况来源可在新电脑独立核查。

| 数据层 | 内容 | 用途 |
|---|---|---|
| 原始归档 | 73个文件，逐文件大小/sha清单 | 重建、追溯及后续另行登记的新研究 |
| v1原始纳入范围 | normal/normal1/normal2，各5191行 | 三次正常重复试验；其余候选排除理由见source_decisions.csv |
| v1处理数据 | 15573原始行，单位统一，保留来源与排除原因 | 审核与窗口构建 |
| 有效目标 | 3510时刻 | 静态模型与L=1/16/32/64共用目标集合 |
| 固定划分 | S1_1、S1_2、S1_3、S2_I、S2_E | T/V/E来源隔离 |
| 少数据清单 | 各split的train_subsets.json | 25%/50%/100%工况组嵌套，V/E固定 |

`near normal1.xls`的Complete工作表在本机xlrd读取时出现KeyError40。原文件完整保存、未修补；它未纳入v1。其余原始归档不因“放进U盘包”而自动成为训练输入。不得把故障数据或未核验正常资格的数据直接追加到v1。

从原始数据重建用于审计（创建新目录，不覆盖准备数据）：

```bash
python run.py build-dataset --data-root ../raw_data/ChillerData --config configs/data_v1.json --output artifacts/data/rebuild_check
python run.py make-splits --dataset artifacts/data/rebuild_check --output artifacts/splits/rebuild_check
```

重建产生的新压缩文件可能因gzip元数据/依赖版本而有不同字节哈希；应比较来源行、数值、资格和分组内容。正式训练直接使用随包dataset_v1/v1；不要手动把新文件哈希填回旧split绕过检查。

若确需扩大正常数据范围：先记录候选独立试验身份、控制程序、正常资格、单位/时间和工况覆盖，再创建dataset_v2与新划分、重新拟合所有训练量、重新登记比较协议。尤其normal b为反向工况顺序，不能用v1固定摘要恢复规则直接混入。扩大数据不是当前首次训练的前置任务。

核验入口：

```bash
python scripts/verify_bundle.py ..
python scripts/verify_pretraining.py --dataset artifacts/data/dataset_v1 --splits artifacts/splits/v1 --output artifacts/protocol/portable_data_check.json
```

逐文件原始清单：artifacts/protocol/usb_raw_manifest.json；整个包的校验：包根bundle_manifest.json。
