# -*- coding: utf-8 -*-
"""Run technical export checks for the updated Figure 3-6 package."""
from __future__ import annotations

import json
from pathlib import Path
import xml.etree.ElementTree as ET

from PIL import Image, ImageStat


ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "QA_export_report.json"


def raster_record(path: Path) -> dict:
    with Image.open(path) as image:
        image.load()
        dpi = image.info.get("dpi", (None, None))
        if isinstance(dpi, (int, float)):
            dpi = (float(dpi), float(dpi))
        else:
            dpi = tuple(float(value) if value is not None else None for value in dpi[:2])
        extrema = ImageStat.Stat(image.convert("RGB")).extrema
        nonblank = any(low != high for low, high in extrema)
        dpi_ok = all(value is not None and abs(value - 600.0) <= 1.0 for value in dpi)
        return {
            "file": str(path.relative_to(ROOT)),
            "format": image.format,
            "width_px": image.width,
            "height_px": image.height,
            "dpi": list(dpi),
            "dpi_600_ok": dpi_ok,
            "nonblank": nonblank,
        }


def svg_record(path: Path) -> dict:
    root = ET.parse(path).getroot()
    text_count = sum(1 for element in root.iter() if element.tag.rsplit("}", 1)[-1] == "text")
    return {
        "file": str(path.relative_to(ROOT)),
        "viewBox": root.attrib.get("viewBox"),
        "viewBox_ok": bool(root.attrib.get("viewBox")),
        "editable_text_elements": text_count,
        "editable_text_ok": text_count > 0,
    }


def main() -> None:
    rasters = [raster_record(path) for path in sorted(ROOT.glob("Figure[3-6]/**/Figure*.png"))]
    rasters += [raster_record(path) for path in sorted(ROOT.glob("Figure[3-6]/**/Figure*.tiff"))]
    svgs = [svg_record(path) for path in sorted(ROOT.glob("Figure[3-6]/**/Figure*.svg"))]

    expected_panels = {"Figure3": 4, "Figure4": 3, "Figure5": 2, "Figure6": 3}
    panel_counts = {
        name: len(list((ROOT / name / "independent_panels").glob("*.svg")))
        for name in expected_panels
    }
    failures = []
    failures.extend(item["file"] for item in rasters if not item["dpi_600_ok"] or not item["nonblank"])
    failures.extend(item["file"] for item in svgs if not item["viewBox_ok"] or not item["editable_text_ok"])
    failures.extend(
        f"{name}/independent_panels: expected {expected}, found {panel_counts[name]}"
        for name, expected in expected_panels.items()
        if panel_counts[name] != expected
    )

    report = {
        "backend": "Python/matplotlib",
        "raster_checks": rasters,
        "svg_checks": svgs,
        "independent_svg_panel_counts": panel_counts,
        "expected_independent_svg_panel_counts": expected_panels,
        "status": "PASS" if not failures else "FAIL",
        "failures": failures,
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "raster_files": len(rasters),
        "svg_files": len(svgs),
        "panel_counts": panel_counts,
        "failures": failures,
        "report": str(REPORT),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
