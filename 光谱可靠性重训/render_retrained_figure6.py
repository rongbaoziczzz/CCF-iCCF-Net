# -*- coding: utf-8 -*-
"""Render the retrained Figure 6 composite and independent panels."""
from __future__ import annotations

import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parent
PLOT_CODE = PACKAGE_ROOT / "绘图" / "Figure6_真实模型归因优化版"
DATA_DIR = HERE / "Figure6_重训结果"
RESULT_DIR = PACKAGE_ROOT / "Unified-CCF-iCCF-Net_spectral_reliability"
sys.path.insert(0, str(PLOT_CODE))

import render_figure6_from_exports as composite  # noqa: E402


def main() -> None:
    composite.DATA_DIR = DATA_DIR
    composite.RESULT_DIR = RESULT_DIR
    composite.main()

    import render_figure6_individual_panels as panels

    panels.DATA_DIR = DATA_DIR
    panels.RESULT_DIR = RESULT_DIR
    panels.OUT = DATA_DIR / "Figure6_abc独立原始图"
    panels.main()


if __name__ == "__main__":
    main()
