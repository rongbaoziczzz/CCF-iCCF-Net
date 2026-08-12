# CCF-iCCF-Net

CCF-iCCF-Net是一个面向茶叶理化指标预测的图像—光谱双专家模型。本仓库是自包含版本，包含训练代码、原始实验数据、初始化权重、基线模型、光谱可靠性重训模型、预测结果及Figure 3–6支撑材料。

## 仓库结构

- `数据/`：标签、天气、96份图像和96份光谱数据。
- `CCF-iCCF模型/01_核心代码/`：CCF、iCCF、统一双专家模型及后处理代码。
- `光谱+图像/CCF-Net_光谱图像融合_冷热联合结果_400_1000nm/`：CCF初始化权重。
- `iCCF-Net_400_1000nm/`：iCCF四折初始化权重。
- `Unified-CCF-iCCF-Net_400_1000nm/`：光谱可靠性重训前的统一基线模型。
- `光谱可靠性重训/`：噪声感知光谱预处理、可靠性约束和重训入口。
- `Unified-CCF-iCCF-Net_spectral_reliability/`：当前最新版四折模型和预测结果。
- `绘图/`与`Figure3-6_新模型结果/`：归因分析和论文制图支撑文件。

## 获取仓库

本仓库使用Git LFS保存图像、模型权重和其他二进制科研文件。克隆前请先安装Git LFS：

```bash
git lfs install
git clone https://github.com/rongbaoziczzz/CCF-iCCF-Net.git
cd CCF-iCCF-Net
git lfs pull
```

## 安装依赖

建议创建独立Python环境：

```bash
python -m venv .venv
```

Windows：

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Linux/macOS：

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

如需特定CUDA版本，请根据PyTorch官方说明安装与本机CUDA兼容的`torch`，再安装其余依赖。

## 验证最新版模型

在仓库根目录执行：

```bash
python -u "光谱可靠性重训/train_noise_aware_unified.py" --output-dir "Unified-CCF-iCCF-Net_spectral_reliability"
```

该命令会复用仓库内已有四折检查点，重新执行数据加载、四折推理和指标后处理。若需重新训练，请将输出指向新目录并添加`--force`：

```bash
python -u "光谱可靠性重训/train_noise_aware_unified.py" --output-dir "retraining_output" --force
```

## 可移植性

- 运行代码不包含本机盘符、用户目录或固定工作目录。
- 数据、权重、结果和绘图依赖均位于仓库内部。
- 路径通过`pathlib.Path(__file__)`相对于脚本位置解析。
- Matplotlib和Python运行缓存不纳入版本控制。

更完整的目录说明和本机验证记录见`README_自包含运行与验证.md`。

## 结果说明

当前结果包含既定的批次校准规则。内部跨实验OOF中部分指标仍不稳定，因此不应将当前结果解释为已经证明未知新批次的零样本泛化性能。
