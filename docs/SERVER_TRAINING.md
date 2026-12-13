# Linux服务器训练：使用当前统一流程

当前代码只保留一套训练流程，完整命令见[训练清单](USB_TRAINING_CHECKLIST.md)。不再使用2026-12-04旧包及其安装步骤。

## 环境与目录

- 使用GitHub main当前代码，另备准备数据、固定划分及项目同级的mamba_compat源码；GitHub不包含这些数据与源码归档。
- 当前环境规格为[env_wsl2080.json](../configs/env_wsl2080.json)：Python3.10、PyTorch2.6.0/cu124、CUDA工具链12.4、官方Mamba v2.2.6.post3。
- 原生Ubuntu22.04服务器无需安装WSL。CUDA工具链使用与服务器系统对应的仓库，不执行训练清单中的wsl-ubuntu仓库安装命令；已有环境先核对nvcc、驱动和GPU。
- 目标GPU兼容性仍须实际预检，预设环境不代表已在该服务器验证。

## 执行顺序

基础依赖、CUDA工具链、数据和mamba_compat源码准备就绪后，从项目根目录执行：

```bash
bash server/install_wsl_env.sh
source .venv-wsl2080/bin/activate
bash server/preflight.sh
```

安装脚本名带wsl，但在符合上述前提的原生Linux上也可使用。仅在预检通过后执行：

```bash
bash server/first_day.sh day1
```

随后按[训练清单 G–L 节](USB_TRAINING_CHECKLIST.md)完成V调参、五套划分选优冻结、正式三种子、配对消融、少数据和结果导出。A02/A04分别复用A01/M09的检查点推理；不要单独训练它们。

服务器连接、资源分配与任务提交由实际服务器条件确定。这里的命令不会自动建立SSH连接或申请算力。
