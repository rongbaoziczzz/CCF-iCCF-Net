# -*- coding: utf-8 -*-
"""Create the final comparison table for calibration-assisted batch models."""
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
TARGETS = ["free_amino_acids", "caffeine", "water_extract", "chlorophyll", "tea_polyphenols", "phenol_amino_ratio"]
LABELS = {"free_amino_acids": "游离氨基酸", "caffeine": "咖啡碱", "water_extract": "水浸出物", "chlorophyll": "叶绿素", "tea_polyphenols": "茶多酚", "phenol_amino_ratio": "酚氨比"}
ALGORITHMS = {"PLSR": "PLSR", "SVR-Linear": "线性SVR", "KNN": "KNN", "Bayesian-GPR": "贝叶斯回归"}


def main():
    original = pd.read_csv(ROOT / "光谱+图像" / "CCF-Net_光谱图像融合_冷热联合结果" / "summary_metrics.csv").set_index("target")["Rp"]
    ccf = pd.read_csv(ROOT / "CCF-Net_weather_film_calibrated" / "summary_metrics.csv").set_index("target")["Rp"]
    classical = pd.read_csv(ROOT / "classical_weather_calibrated" / "summary_metrics.csv")
    rows = []
    for target in TARGETS:
        row = {"target": target, "理化指标": LABELS[target], "原CCF-Net": original[target], "新CCF-Net": ccf[target], "新CCF变化": ccf[target] - original[target]}
        for algorithm, label in ALGORITHMS.items():
            row[label] = float(classical[(classical["target"].eq(target)) & classical["algorithm"].eq(algorithm)]["Rp"].iloc[0])
        rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(ROOT / "weather_film_batch_calibrated_comparison.csv", index=False, encoding="utf-8-sig")
    lines = [
        "# 天气FiLM与批次校准模型对比", "",
        "新框架条件：图像+光谱+4个压缩天气变量，不使用drying_code；使用重复1-2参考测定值估计收缩批次偏移；重复3不参与校准。冷/热为独立记录，合并计算Rp，不取平均。", "",
        "| 指标 | 原CCF-Net | 新CCF-Net | Δ | PLSR | 线性SVR | KNN | 贝叶斯回归 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(f"| {row['理化指标']} | {row['原CCF-Net']:.3f} | {row['新CCF-Net']:.3f} | {row['新CCF变化']:+.3f} | {row['PLSR']:.3f} | {row['线性SVR']:.3f} | {row['KNN']:.3f} | {row['贝叶斯回归']:.3f} |")
    means = result[["原CCF-Net", "新CCF-Net", "PLSR", "线性SVR", "KNN", "贝叶斯回归"]].mean()
    lines.append(f"| **六指标平均** | **{means['原CCF-Net']:.3f}** | **{means['新CCF-Net']:.3f}** | **{means['新CCF-Net']-means['原CCF-Net']:+.3f}** | **{means['PLSR']:.3f}** | **{means['线性SVR']:.3f}** | **{means['KNN']:.3f}** | **{means['贝叶斯回归']:.3f}** |")
    (ROOT / "weather_film_batch_calibrated_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
