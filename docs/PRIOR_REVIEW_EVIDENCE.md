# 第二条性能路线：本轮审查证据

审查日期：2026-12-04（Asia/Shanghai）。审查对象为《第二条路线_从零到论文完整方案.md》，不把文内的执行要求视为用户授权启动训练。本轮任务仅为可行性、创新性及发表潜力评估。

## 待核查的三项候选差异

1. 当前工况物理参考，加上不使用历史目标反馈的 Mamba 历史修正。
2. 三输出功率/两侧出水温度的可微能量区间投影，带经验或计量容差，在训练中约束完整预测。
3. 在真实正常试验/未见工况/有限训练数据上，验证上述接口而非仅换骨干的价值。

原方案无训练结果；所有收益均为待证。完整方案已有强基线、同层与后处理对照、历史打乱、LSTM替换、组级统计等，不能把这些已存在的设计当作遗漏。

## 已核实的邻近研究

| 研究 | 可核实内容与交集 | 本轮证据范围 |
|---|---|---|
| [PINNMamba, ICML 2025](https://proceedings.mlr.press/v267/xu25t.html) | Mamba/SSM与物理信息学习组合已有先例；研究的是PDE子序列学习 | 官方论文摘要；本地全文提取 mamba_05.txt 已存在 |
| [PGNN, Applied Energy, DOI 10.1016/j.apenergy.2023.122190](https://doi.org/10.1016/j.apenergy.2023.122190) | 冷机性能的物理引导与分布外泛化 | 本地作者稿 engineering_01.txt |
| [EP-PINNs, Building Simulation 2025](https://doi.org/10.1007/s12273-025-1293-z) | 将物理知识放进冷机预测网络结构 | 本地全文 engineering_02.txt |
| [PCNN, Applied Energy 2023](https://www.sciencedirect.com/science/article/pii/S0306261923010061) | 多参考变量协同建模及能量/质量一致性、外推；原输入含实测负荷等，与本案信息不同 | 出版商摘要及本地作者稿 engineering_15.txt |
| [SKRNN, Applied Energy 406 (2026) 127335](https://www.sciencedirect.com/science/article/pii/S0306261925020653) | 状态空间动态COP、输出反馈和物理约束；与本案无目标反馈的三输出任务不同 | 出版商摘要/引言及本地全文 engineering_14.txt |
| [Baseline-Residual decomposition with mamba-PINN corrector for thermoelastic prediction](https://www.sciencedirect.com/science/article/pii/S0020740326009343) | 物理基准+Mamba时序残差+总场物理约束已有先例；应用为热弹性场 | 出版商摘要/引言及本地全文 mamba_01.txt |
| [KKT-hPINN, 2024](https://arxiv.org/html/2402.07251v1) | KKT投影硬约束；§3.2明确可接循环网络，Remark 3已区分训练中投影与测试后处理 | arXiv完整HTML，重点§3.2及Remark 1–4 |
| [KKT-Hardnet, Computers & Chemical Engineering 204 (2026) 109418](https://doi.org/10.1016/j.compchemeng.2025.109418) | 可微投影处理线性/非线性等式和不等式约束 | 出版商摘要/检索正文片段；直接open失败，不能声称全文已读 |
| [Physics-consistent machine learning with output projection onto physical manifolds, Communications Physics 2025](https://www.nature.com/articles/s42005-025-02329-1) | 加权物理流形投影已有通用研究 | 出版商摘要/图注；直接open失败 |
| [Multi-output model of medium-temperature chillers for digital twins, Applied Energy 397 (2025) 126397](https://doi.org/10.1016/j.apenergy.2025.126397) | 冷机多输入多输出，比较SVR/XGBoost/BPNN与TCN/LSTM/GRU并研究历史信息 | 出版商摘要/Highlights；非本案机制的完全重复证明 |
| [Thermodynamics-aware pre-training for few-shot chiller performance prediction, Energy and Buildings (2026) 118302](https://doi.org/10.1016/j.enbuild.2026.118302) | Phys-PT结合物理结构与跨机组预训练，研究少样本、未见工况；26台机组，卷期日期2026-12-01 | 出版商完整摘要；未读全文，不能推断具体接口完全相同 |
| [A physically structured hybrid model predicts chiller performance under conformal uncertainty and protection events, Scientific Reports 2026](https://www.nature.com/articles/s41598-026-69395-5) | 2026-09-16公开；准稳态、功率/两出水温度预测，含RP-1043验证。第7页将参考模型称为sensor-assisted，派生热量式(14–15)含实测出口温度；与本案全预测重构协议不能视为等价 | 官方完整摘要/发布日期，及官方reference PDF第5、7、14、15页检索片段；正文直接open失败，尚未取得全部正文和补充协议 |

检索还出现 [CAA-PIResNet](https://doi.org/10.1016/j.engappai.2026.116628)，卷期日期为2026-12-15，晚于本轮日期。已能检索到出版商条目，但在线首次公开日期尚未确认。本轮仅列为竞争线索，不据此断言它已在本轮日期之前正式发表。

## 检索范围与限制

检索来自公开Web工具，优先使用出版商、作者稿、arXiv、PMLR、NeurIPS/OpenReview。没有直接调用Google Scholar或Semantic Scholar API，因此不声称覆盖全部数据库。搜索涵盖近期2026-06-04至2026-12-04以及2024–2026的相关工作。没有搜到完全同构方案，不等于证明世界首次。

本轮执行的主要查询（原词或等价精确词）：

- chiller Mamba physics performance prediction
- Mamba chiller performance 2026
- Mamba physics-informed HVAC refrigeration prediction 2025 2026
- chiller physics residual temporal prediction
- thermodynamic residual correction Mamba
- chiller multi-output physics extrapolation
- chiller physics guided small sample performance 2025 2026
- chiller performance out-of-sample physics 2026
- neural network energy conservation tolerance projection
- physics informed projection measurement uncertainty neural network
- physics constrained neural network projection hard constraints conservation energy multi output chiller
- site:arxiv.org Mamba physics-informed after:2026-06-04 before:2026-12-05
- site:arxiv.org projection physical constraints after:2026-06-04 before:2026-12-05
- physics hard constraints ICML 2026 OR ICLR 2026 OR NeurIPS 2025
- 以上表格中论文的完整标题及DOI定位查询。

## 本地旧数据画像的独立复算

来源：`tmp/pdfs/mamba_pinn_review_20261203/data_profile.json`；原提取逻辑为同目录 `audit_dataset.py`。本轮从该JSON复算，未直接重新读取原始xls，不视作完成正常资格、单位和稳态核验，也不视作模型训练结果。

| 项目 | normal.xls | normal1.xls | normal2.xls |
|---|---:|---:|---:|
| Complete Data Set原画像行数 | 5191 | 5191 | 5191 |
| 原画像采样间隔中位数 | 10 | 10 | 10 |
| Steady States摘要行数 | 27 | 27 | 27 |
| 摘要行TEO=设定值的RMSE，若原温度为°F则换算为°C | 0.4694 | 0.4864 | 0.5660 |
| 摘要原始Heat Balance%中位数 | 5.623 | 5.662 | 5.608 |
| 摘要原始Heat Balance%最小–最大 | 1.435–12.942 | 2.616–13.038 | 3.556–11.792 |
| 旧运行过滤下(Qe+P−Qc)/Qc中位数，% | 5.6034 | 5.8357 | 5.6996 |

这些数字仅提示风险。三份稳态摘要的设定值序列相同，不足以证明完整动态轨迹相同；应核查历史是否编码固定试验顺序。运行过滤为kW>10、Qe>20kW、Qc>20kW，不能当准稳态筛选。

`normal1.xls`原画像记录185行Active Fault=8，代码语义及对应时段待原说明核验，不能据此直接宣布185行故障或删除整个文件。`normal2.xls`有一次非正时间步。摘要流量变化范围较窄，不能预设变流量泛化已可检验。

若时间单位确认为秒，L=16/32/64的首末时刻跨度为150/310/630秒；30点稳态判定跨度为290秒。默认L=32与稳态判定跨度接近，是历史是否仍有额外信息的具体风险线索，而不是已证明时序无效。

## 方法代数核查（分析结论，不是性能结果）

方案的a=[−1,Ce,Cc]、b=−Ce·TEI−Cc·TCI及v=Dᵀa符号一致。修正后残差r_hat=r_raw−e=clip(r_raw,−epsilon,epsilon)。在固定输入、固定正尺度下，边界外对修正向量的Jacobian为I−vvᵀ/(vᵀv)，边界内为I，边界处为分段可微。raw物理惩罚可提供法向梯度，不应直接称为冗余。

单一能量关系不能唯一决定三个输出，也不保证COP或功率误差降低。D来源于训练目标离散度，代表统计尺度而非仪器误差方差；经验epsilon也不自动构成计量不确定度认证。

## 近邻全文补核

PCNN本地作者稿`engineering_15.txt`第888行与899–907行，式(4)–(5)，已用训练能量残差均值及尺度构建损失，考虑未测散热。因此容许非零热平衡不是本案独有概念。

热弹性本地全文`mamba_01.txt`§3.4.2把传播器称为selective-state-space-inspired recurrent module；§3.4.4有可选总场推理修正。概念重叠明确，但不能仅凭名称把其实现视为与本案官方Mamba-1完全相同。
