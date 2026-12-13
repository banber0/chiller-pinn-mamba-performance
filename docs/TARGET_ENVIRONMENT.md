# 目标电脑环境登记

当前：PREPARED_NOT_VALIDATED。用户确认Windows、2080、32GB显存；未访问目标电脑，安装脚本尚未在其上运行。

声明配置：configs/env_wsl2080.json。安装顺序：Ubuntu22.04/WSL2 → CUDA toolkit12.4 → Python3.10 venv → PyTorch2.6.0 cu124 → 固定应用依赖 → 官方Mamba2.2.6.post3源码 → pip check → preflight → 保存完整依赖锁。

环境spec规范JSON的SHA256前8位：69cc99b3。预设名wsl2080-cu124-v1。未在目标机器构建，验证栏待填写；不能将metadata版本存在检查当作环境兼容性实测。

Mamba兼容源码来自官方tag v2.2.6.post3、commit10b5d6358f27966f6a40e4bf0baa17a460688128。使用原官方Mamba-1类；该类文件与原e9594ce快照逐字节一致。包装/算子接口版本变化已记录，不能把两个整包称完全相同。所有正式模型与消融统一在选定环境中运行。

目标机填写：

- 日期/操作者：
- Windows/WSL/Ubuntu版本：
- GPU准确名称/专用显存/空闲显存：
- 系统内存/可用磁盘：
- Windows驱动版本：
- Python/Torch/torch.version.cuda/nvcc：
- Mamba版本与import路径：
- preflight日志与PASS见证文件：
- 完整requirements锁：
- 首个真实开发run与runtime：
- 故障及解决方法：

只在目标机实际通过检查后把状态改为VALIDATED，并引用输出路径。新的依赖栈视为新环境，不能直接沿用已冻结配置的实验比较。
