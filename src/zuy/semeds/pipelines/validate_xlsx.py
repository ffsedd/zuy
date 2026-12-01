"""Validate workbook rows before the SEM/EDS table pipeline consumes them."""

import math
import re
from pathlib import Path

import pandas as pd

from zuy.common.logger import setup_logger
from zuy.semeds.pipelines.paths import site_identity

logger = setup_logger(__name__)


def _numeric(value: object) -> bool:
    if value is None or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(str(value).strip()))
    except ValueError:
        return False


def validate_workbook(path: Path) -> dict[str, int]:
    """Reject rows that the first-sheet table reader cannot safely process."""
    counts = {"weight": 0, "oxide": 0}
    seen: dict[tuple[int, int, str, int], str] = {}
    with pd.ExcelFile(path, engine="openpyxl") as workbook:
        for sheet_no, sheet_name in enumerate(workbook.sheet_names):
            sheet = pd.read_excel(
                workbook, sheet_name=sheet_name, header=None, dtype=object, keep_default_na=False
            )
            header: dict[str, int] | None = None
            category = ""
            for row_no, cells in enumerate(sheet.itertuples(index=False, name=None), 1):
                values = [None if pd.isna(value) or value == "" else value for value in cells]
                if not any(value is not None and str(value).strip() for value in values):
                    continue
                location = f"{path.name}, sheet {sheet_name!r}, row {row_no}"
                first = str(values[0]).strip() if values[0] is not None else ""
                if sheet_no == 0 and re.match(r".*Label.*", first):
                    names = [str(v).strip() if v is not None else "" for v in values]
                    nonempty = [name for name in names if name]
                    if len(nonempty) != len(set(nonempty)):
                        raise ValueError(f"{location}: duplicate column headers")
                    header = {name: i for i, name in enumerate(names) if name}
                    category = "weight" if "O" in header else "oxide"
                    continue
                if sheet_no != 0 or header is None:
                    if any(_numeric(value) for value in values):
                        raise ValueError(f"{location}: numeric row outside a supported table")
                    continue

                def value(name: str) -> object:
                    index = header.get(name)
                    return values[index] if index is not None and index < len(values) else None

                label = value("Label")
                if label is None:
                    label = value("Spectrum Label")
                match = re.search(r"\d+", str(label)) if label is not None else None
                if not match:
                    raise ValueError(f"{location}: missing or invalid measurement label {label!r}")
                sample = value("Project Path (2)")
                site = value("Project Path (3)")
                if sample is None:
                    project_path = value("Project Path")
                    parts = str(project_path).split("/") if project_path is not None else []
                    sample = parts[1] if len(parts) == 3 else None
                    site = parts[2] if len(parts) == 3 else None
                sample_match = re.fullmatch(r"\s*(\d+)[_vV-](\d+)\s*", str(sample))
                if not sample_match:
                    raise ValueError(
                        f"{location}: missing or invalid sample identifier {sample!r}"
                    )
                for index, cell in enumerate(values):
                    if index not in header.values() and cell is not None and str(cell).strip():
                        raise ValueError(f"{location}, column {index + 1}: value without a header")
                for name, index in header.items():
                    if name in {"Label", "Spectrum Label", "Project Path"} or name.startswith(
                        "Project Path ("
                    ):
                        continue
                    cell = values[index] if index < len(values) else None
                    if cell is not None and str(cell).strip() and not _numeric(cell):
                        raise ValueError(f"{location}, column {name!r}: invalid number {cell!r}")
                if category == "weight":
                    site_key = site_identity(site) if site is not None else ""
                    key = (int(sample_match[1]), int(sample_match[2]), site_key, int(match[0]))
                    if key in seen:
                        raise ValueError(
                            f"{location}: duplicate measurement {key}; first at {seen[key]}"
                        )
                    seen[key] = location
                counts[category] += 1
            if sheet_no == 0 and header is None:
                raise ValueError(f"{path.name}, sheet {sheet_name!r}: no recognized Label header")
    logger.info("Validated %s: %s weight rows, %s oxide rows", path, *counts.values())
    if counts["oxide"]:
        logger.warning("%s: %s oxide rows are excluded from sample outputs", path, counts["oxide"])
    return counts
