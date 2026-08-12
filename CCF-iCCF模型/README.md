# CCF-iCCF模型归档

本目录集中保存统一 CCF-iCCF 双专家模型的代码、训练权重、预测结果、开发过程模型及对比实验。归档采用复制方式建立，原有 CCF-Net、iCCF-Net 和结果目录未被移动或覆盖。

## 目录结构

### 01_核心代码

- `train_unified_dual_expert.py`：统一 CCF-iCCF 双专家模型训练入口。
- `postprocess_unified_dual_expert.py`：四折集成、OOF批次偏移和指标计算。
- `train_ccf_net_pytorch.py`：CCF专家结构及数据预处理依赖。
- `train_iccfnet.py`、`postprocess_iccfnet.py`：iCCF专家训练与统计处理。
- `benchmark_unified_inputs_classical.py`：相同输入条件下的经典模型基线。
- `basic_non_tree_benchmark.py`、`classical_ml_benchmark.py`：PLSR、线性SVR、KNN和贝叶斯GPR依赖。
- 其余脚本保存天气CCF、批次校准和后验路由的开发过程。

### 02_统一模型结果

当前统一模型的四折权重、训练历史、原始预测、OOF结果、批次校准偏移、最终预测、性能汇总及比较表。核心文件：

- `unified_exp1.pt` 至 `unified_exp4.pt`：四个完整实验留一折的模型权重。
- `summary_metrics.csv`：当前模型重复3上的合并Rp、R2和RMSEP。
- `predictions.csv`：逐样本预测。
- `oof_metrics.csv`、`oof_predictions.csv`：重复1-2内部跨实验验证。
- `model_comparison_rp.csv`：统一模型与经典模型比较。
- `modality_ablation_comparison_rp.csv`：统一模型与仅图像、仅光谱模型比较。
- `model_comparison_report.md`：结果解释和泛化风险审计。

### 03_iCCF前置与路由结果

保存原始iCCF模型、批次校准iCCF、平衡优势路由和三专家路由。这些结果用于确定水浸出物与叶绿素由iCCF专家负责的设计。

### 04_天气CCF与融合开发

保存天气FiLM CCF、天气与旧CCF融合、后验优势路由及不使用干燥条件的天气模型。当前统一模型的咖啡碱天气残差头来源于该阶段的分析。

### 05_对比实验

- `经典模型_同输入`：图像、光谱、干燥代码和4个压缩天气变量条件下的PLSR、线性SVR、KNN和贝叶斯GPR。
- `仅光谱_CCF`：CCF-Net仅光谱消融结果。
- `仅图像_CCF`：CCF-Net仅图像消融结果。

### 06_初始化权重

保存统一模型四折训练所使用的CCF与iCCF初始化权重，便于追踪模型来源。统一模型最终权重已在`02_统一模型结果`中独立保存。

### 07_比较文档

保存天气输入、是否使用干燥代码和批次校准的阶段性比较表与说明。

### 08_网络结构图

保存统一CCF-iCCF-Net的代码忠实网络结构图，包括可编辑SVG、矢量PDF、300 dpi TIFF、PNG预览、复现脚本以及中英文论文图注。

## 当前统一模型

- CCF专家：游离氨基酸、茶多酚，以及带有界天气残差的咖啡碱头。
- iCCF专家：水浸出物、叶绿素。
- 酚氨比：逐样本使用茶多酚预测值除以游离氨基酸预测值。
- 输入：图像、光谱、标准化干燥代码和4个压缩天气变量。
- 参数量：184,158。
- 训练：重复1-2；重复3作为预测集；完整实验批次留一早停。
- 冷热处理：冷、热测定值是独立记录，合并计算一个Rp，不分别计算且不取平均。

## 当前重复3结果

| 指标 | Rp |
|---|---:|
| 游离氨基酸 | 0.884 |
| 咖啡碱 | 0.501 |
| 水浸出物 | 0.847 |
| 叶绿素 | 0.805 |
| 茶多酚 | 0.719 |
| 酚氨比 | 0.875 |
| 六指标平均 | 0.772 |

## 结果边界

重复3在探索过程中已被多次查看，因此当前数值属于探索性留出结果，不是完全未触碰的最终外部验证。内部跨实验OOF中咖啡碱、水浸出物和叶绿素仍不稳定。论文可以报告统一框架在当前重复3上提高了平均Rp，但不能据此宣称已经证明跨批次泛化优势。

经典模型与统一模型使用0.5收缩的批次校准偏移，该偏移仅由重复1-2的完整实验留一OOF残差估计，未使用重复3标签。该结果代表已知实验批次的校准辅助预测，不等同于未知新批次的零样本泛化。

## 环境与数据

- 建议使用Python 3.9或更高版本，并通过仓库根目录的`requirements.txt`安装依赖。
- 原始标签、天气、图像和光谱数据均位于仓库根目录的`数据`文件夹。
- 所有运行路径均根据脚本自身位置解析，不依赖本机盘符或用户目录。

## 复现入口

在仓库根目录下运行：

```bash
python -u "CCF-iCCF模型/01_核心代码/train_unified_dual_expert.py"
python "CCF-iCCF模型/01_核心代码/postprocess_unified_dual_expert.py" --output-dir "Unified-CCF-iCCF-Net_400_1000nm"
python "CCF-iCCF模型/01_核心代码/benchmark_unified_inputs_classical.py"
```

训练脚本会复用已有权重。若要进行新的正式外部验证，应冻结模型、参数和校准规则，并使用未参与当前探索的新批次数据。
