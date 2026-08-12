# 新训练 CCF-iCCF 模型：Figure 3-6 结果与制图 QA

## 模型与数据来源

- 模型：加入光谱可靠性约束后重新训练的 CCF-iCCF。
- 检查点：`unified_exp1.pt`、`unified_exp2.pt`、`unified_exp3.pt`、`unified_exp4.pt`。
- 交叉验证：4 folds；冷、热测量作为独立记录保留在同一 fold 中，汇总时不求平均。
- 图中预测与门控统计：64 条 held-out records；有效门控权重取 4 个检查点和 64 条记录的均值。
- CCF 路由目标的 context 分支在图中标为 `fusion/context`；iCCF 路由目标使用实际 fusion expert。

## 当前模型结果

| 指标 | Rp |
|---|---:|
| 游离氨基酸（FAA） | 0.896 |
| 咖啡碱（CAF） | 0.480 |
| 水浸出物（WE） | 0.811 |
| 叶绿素（CHL） | 0.781 |
| 茶多酚（TP） | 0.696 |
| 酚氨比（P/A） | 0.875 |
| 六指标平均 | 0.757 |

这些数值是用于 Figure 3-5 的 batch-calibrated 结果。未校准的六个目标 Rp 分别为 0.632、0.280、0.510、0.704、0.606 和 0.686。校准采用按实验批次估计的 OOF 残差偏移及 0.5 收缩系数，因此这些结果不应解释为完全独立、无需批次校准的外部泛化性能；用于新批次部署前，应在独立数据上重新验证校准策略。部分目标的 OOF 表现仍较弱，尤其是水浸出物、咖啡碱和叶绿素，因此不能表述为所有目标的预测性能均得到提升。

## 光谱可靠性更新

- 光谱预处理：31 点对称三角平滑，随后构建 SNV、一阶导数和二阶导数通道。
- 重点波段：500-600 nm 和 670-730 nm。
- 降权边缘波段：400-500 nm 和 900-1000 nm；最低可靠性权重为 0.18。
- 训练稳健性约束：边缘扰动尺度 0.035，边缘不变性损失权重 0.1。
- Figure 6 使用 4 个新检查点重新计算 Integrated Gradients。光谱基线为零标准化输入，光谱 IG 12 steps，图像 IG 24 steps；热点未被人工插入。

## 比较口径

图像单模态、光谱单模态及 PLSR、SVR、KNN、Bayesian GPR 等比较模型没有重新训练。Figure 3-5 仅更新统一 CCF-iCCF 模型预测，并据此重新计算与这些既有比较结果之间的差值、排序和配对统计。

## 导出与验收

- Python/matplotlib 独立完成绘图、预览和导出。
- Figure 3-6 均提供 SVG、PDF、600 dpi PNG 和 600 dpi TIFF。
- 独立分图：Figure 3 为 a-d，Figure 4 为 a-c，Figure 5 为 a-b，Figure 6 为 a-c。
- 自动 QA：34 个正式 PNG/TIFF 均为非空图像且 600 dpi 元数据合格；17 个 SVG 均含有效 `viewBox` 和可编辑 `<text>` 元素。
- 机器可读检查结果见 `QA_export_report.json`，复核脚本见 `qa_updated_figure3_6.py`。
