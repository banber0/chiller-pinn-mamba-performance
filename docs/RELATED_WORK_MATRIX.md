# P000：近邻与研究定位登记

继承2026-12-04已完成的文献核查记录 `PRIOR_REVIEW_EVIDENCE.md`，保留其中证据层级。此表用于固定实验问题，不声称本轮重新检索所有文献或证明世界首次。引用全文和发表日期终检在论文阶段继续。

| 近邻 | 已知交集 | 本项目需明确的差异/对照 |
|---|---|---|
| [PINNMamba，ICML 2025](https://proceedings.mlr.press/v267/xu25t.html) | 物理信息学习结合Mamba | PDE与冷机代数性能任务不同；组合名称不是创新 |
| [PGNN，Applied Energy](https://doi.org/10.1016/j.apenergy.2023.122190) | 冷机物理引导、分布外泛化 | 需同信息强基线和S2证据 |
| [EP-PINNs，Building Simulation](https://doi.org/10.1007/s12273-025-1293-z) | 冷机网络内嵌物理结构 | 不能只把物理放入结构当作贡献 |
| [PCNN](https://www.sciencedirect.com/science/article/pii/S0306261923010061) | 多参考变量与能量一致性、非零热平衡损失 | 原输入含实测负荷；本协议不用目标派生负荷；经验容差非独有 |
| [SKRNN](https://www.sciencedirect.com/science/article/pii/S0306261925020653) | 动态COP与物理约束、输出反馈 | 本任务无目标反馈，预测三输出 |
| [热弹性基准–残差Mamba-PINN](https://www.sciencedirect.com/science/article/pii/S0020740326009343) | 物理基准+时序残差+总场物理约束 | 任务不同；原文模块身份与官方Mamba不同，概念重叠仍明确 |
| [KKT-hPINN](https://arxiv.org/html/2402.07251v1) | 训练中投影与测试后处理已有区分 | A01/A02/A03是必要机制对照，不能宣称通用接口首次 |
| [KKT-Hardnet](https://doi.org/10.1016/j.compchemeng.2025.109418) | 等式/不等式可微投影 | 当前证据仅摘要与片段，全文需后续核查 |
| [物理流形输出投影](https://www.nature.com/articles/s42005-025-02329-1) | 加权物理输出投影 | 本项目需证明经验能量带与任务接口的实际价值 |
| [冷机数字孪生多输出模型](https://doi.org/10.1016/j.apenergy.2025.126397) | 多输出、时序与XGBoost/LSTM比较 | M03/M06等检验简单历史汇总和成熟骨干是否已足够 |
| [Thermodynamics-aware pre-training](https://doi.org/10.1016/j.enbuild.2026.118302) | 少样本、未见工况、跨机组预训练 | 本项目单机少工况；不混用跨设备主张，证据目前摘要级 |
| [Physically structured hybrid chiller model](https://www.nature.com/articles/s41598-026-69395-5) | 三输出、准稳态、RP-1043、物理结构 | 已见片段含sensor-assisted派生热量；需全文核实信息协议，不能假定等价或不等价 |

论文阶段还应复核CAA-PIResNet等竞争线索及最接近工作的完整协议。当前实验契约将候选价值限定为可被B1/B2/B3证实或否定的接口与信息协议，不预支模型收益。
