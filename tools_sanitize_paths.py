from __future__ import annotations

import os
import re
import shutil
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WINDOWS_PATH = re.compile(r"[A-Za-z]:\\[^\x00\r\n<>\"|]*")


def portable_path(value: str) -> str:
    normalized = value.replace("/", "\\")
    lower = normalized.lower()
    markers = (
        "\\数据\\光谱\\",
        "\\汇报\\光谱\\",
        "\\数据\\teaimage\\",
        "\\teaimage\\",
    )
    for marker in markers:
        index = lower.find(marker.lower())
        if index >= 0:
            suffix = normalized[index + len(marker):]
            if "光谱" in marker:
                return str(Path("数据") / "光谱" / Path(suffix.replace("\\", "/")))
            return str(Path("数据") / "teaimage" / Path(suffix.replace("\\", "/")))
    filename = Path(normalized.replace("\\", "/")).name
    if filename:
        if filename in {"数据.xlsx", "天气.xlsx", "咖啡碱含量分析_HPLC.xlsx"}:
            return str(Path("数据") / filename)
        return filename
    return "."


def replace_paths(text: str) -> tuple[str, int]:
    count = 0

    def substitute(match: re.Match[str]) -> str:
        nonlocal count
        count += 1
        return portable_path(match.group(0))

    return WINDOWS_PATH.sub(substitute, text), count


def sanitize_workbook(path: Path) -> int:
    replacements = 0
    temporary = path.with_suffix(path.suffix + ".tmp")
    with zipfile.ZipFile(path, "r") as source, zipfile.ZipFile(
        temporary, "w", compression=zipfile.ZIP_DEFLATED
    ) as destination:
        for info in source.infolist():
            data = source.read(info.filename)
            if info.filename.endswith((".xml", ".rels")):
                text = data.decode("utf-8", errors="strict")
                text, changed = replace_paths(text)
                replacements += changed
                data = text.encode("utf-8")
            destination.writestr(info, data)
    if replacements:
        os.replace(temporary, path)
    else:
        temporary.unlink()
    return replacements


def main() -> None:
    total_files = 0
    total_replacements = 0
    for path in sorted(ROOT.rglob("*.xlsx")):
        changed = sanitize_workbook(path)
        if changed:
            total_files += 1
            total_replacements += changed
            print(f"sanitized {path.relative_to(ROOT)}: {changed}")
    print(f"files={total_files}; replacements={total_replacements}")


if __name__ == "__main__":
    main()
