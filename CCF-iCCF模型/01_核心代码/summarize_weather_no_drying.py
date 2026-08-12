# -*- coding: utf-8 -*-
"""Summarize Rp changes after replacing drying code with weather context."""
import json
from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TARGETS = ["free_amino_acids", "caffeine", "water_extract", "chlorophyll", "tea_polyphenols", "phenol_amino_ratio"]
TARGET_CN = {
    "free_amino_acids": "游离氨基酸", "caffeine": "咖啡碱", "water_extract": "水浸出物",
    "chlorophyll": "叶绿素", "tea_polyphenols": "茶多酚", "phenol_amino_ratio": "酚氨比",
}


def main():
    original_ccf = pd.read_csv(ROOT / "光谱+图像" / "CCF-Net_光谱图像融合_冷热联合结果" / "summary_metrics.csv").set_index("target")["Rp"]
    weather_ccf = pd.read_csv(ROOT / "CCF-Net_weather_no_drying" / "fusion" / "summary_metrics.csv").set_index("target")["Rp"]
    original_basic = pd.read_csv(HERE / "classical_benchmark" / "basic_non_tree_metrics.csv")
    weather_basic = pd.read_csv(ROOT / "classical_weather_no_drying" / "summary_metrics.csv")
    names = {"PLSR": "PLSR", "SVR-Linear": "LinearSVR", "Bayesian-GPR": "BayesianGPR"}
    rows = []
    for target in TARGETS:
        row = {"target": target, "target_cn": TARGET_CN[target], "CCF-Net_original": original_ccf[target], "CCF-Net_weather": weather_ccf[target]}
        row["CCF-Net_delta"] = row["CCF-Net_weather"] - row["CCF-Net_original"]
        for algorithm, label in names.items():
            before = float(original_basic[(original_basic["target"].eq(target)) & original_basic["algorithm"].eq(algorithm)]["Rp"].iloc[0])
            after = float(weather_basic[(weather_basic["target"].eq(target)) & weather_basic["algorithm"].eq(algorithm)]["Rp"].iloc[0])
            row[f"{label}_original"] = before
            row[f"{label}_weather"] = after
            row[f"{label}_delta"] = after - before
        rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(ROOT / "weather_no_drying_rp_comparison.csv", index=False, encoding="utf-8-sig")
    weather_table = pd.read_csv(ROOT / "CCF-Net_weather_no_drying" / "weather_features_by_experiment.csv")
    config = {
        "algorithm": "CCF-Net with weather context and without drying-condition input",
        "weather_window": "seven days ending on each experiment date",
        "weather_features": [column for column in weather_table.columns if column != "experiment"],
        "drying_code_used_as_input": False,
        "cold_hot_handling": "independent records; pooled Rp; no averaging",
        "split": "replicates 1-2 train; replicate 3 test",
        "validation": "complete-experiment held-out early stopping",
        "test_label_selection": False,
        "warning": "weather is constant within each experiment and can act as an experimental-batch identifier in the replicate split",
    }
    (ROOT / "CCF-Net_weather_no_drying" / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# 天气模态替代干燥编码的Rp对比", "",
        "冷、热测定值作为独立记录保留并合并计算一个Rp，不分别计算、不取平均。天气方案删除drying_code，加入采样日前7天天气汇总。", "",
        "| 指标 | CCF原/天气/Δ | PLSR原/天气/Δ | 线性SVR原/天气/Δ | 贝叶斯回归原/天气/Δ |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['target_cn']} | {row['CCF-Net_original']:.3f}/{row['CCF-Net_weather']:.3f}/{row['CCF-Net_delta']:+.3f} | "
            f"{row['PLSR_original']:.3f}/{row['PLSR_weather']:.3f}/{row['PLSR_delta']:+.3f} | "
            f"{row['LinearSVR_original']:.3f}/{row['LinearSVR_weather']:.3f}/{row['LinearSVR_delta']:+.3f} | "
            f"{row['BayesianGPR_original']:.3f}/{row['BayesianGPR_weather']:.3f}/{row['BayesianGPR_delta']:+.3f} |"
        )
    (ROOT / "weather_no_drying_rp_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
