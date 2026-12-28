import shutil
from io import BytesIO
from pathlib import Path
from typing import Dict, Optional
from zuy.common.logger import setup_logger
import re
import pandas as pd
import xlsxwriter

logger = setup_logger(__name__)


def create_layer_map(zak: int, zmap: Dict[int, Path], measurements: pd.DataFrame) -> None:
    if zak not in zmap:
        logger.warning(f"Zakazka {zak} not found in mapping; cannot create layer map.")
        return

    trg_dir = zmap[zak] / "pytex/sem"
    trg_dir.mkdir(parents=True, exist_ok=True)
    target = trg_dir / "eds_layer_map.xlsx"
    measurements = measurements.reset_index()
    measurements = measurements[measurements["Zakazka"].astype(int) == zak]
    rows = [
        [source, int(sample), site if pd.notna(site) else "", int(spot)]
        for sample, spot, site, source in measurements[
            ["Sample", "No", "Site", "source_file"]
        ].itertuples(index=False, name=None)
    ]
    data = BytesIO()
    with xlsxwriter.Workbook(
        data, {"strings_to_formulas": False, "strings_to_urls": False}
    ) as workbook:
        sheet = workbook.add_worksheet("Layer map")
        sheet.add_table(
            f"A1:H{max(len(rows) + 1, 2)}",
            {
                "data": rows,
                "columns": [
                    {"header": name}
                    for name in (
                        "Export",
                        "Sample",
                        "Site",
                        "Spot",
                        "Layer",
                        "Color",
                        "Status",
                        "Note",
                    )
                ],
            },
        )
        sheet.set_column("A:H", 25 / 1.92)
        sheet.freeze_panes(1, 0)
        repeated = workbook.add_format({"font_color": "#B3B3B3"})
        last_row = max(len(rows) + 1, 2)
        sheet.conditional_format(
            f"A2:A{last_row}",
            {"type": "formula", "criteria": '=AND(ROW()>2,A2<>"",A2=A1)', "format": repeated},
        )
        sheet.conditional_format(
            f"B2:B{last_row}",
            {
                "type": "formula",
                "criteria": '=AND(ROW()>2,B2<>"",B2=B1,A2=A1)',
                "format": repeated,
            },
        )
        sheet.conditional_format(
            f"C2:C{last_row}",
            {
                "type": "formula",
                "criteria": '=AND(ROW()>2,C2<>"",C2=C1,B2=B1,A2=A1)',
                "format": repeated,
            },
        )
    try:
        with target.open("xb") as output:
            output.write(data.getvalue())
    except FileExistsError:
        logger.warning(f"Layer map exists, skipping: {target}")
        return
    logger.info(f"Created layer map: {target}")


def copy_to_zakazky(fp: Path, zmap: Dict[int, Path], rename: Optional[str] = None) -> None:
    pattern = r"(\d{4})v\d+"
    m = re.match(pattern, fp.stem)
    if not m:
        m = next(
            (match for parent in fp.parents if (match := re.fullmatch(pattern, parent.name))), None
        )
    if m:
        zak = int(m.group(1))
    else:
        logger.warning(f"Cannot guess zakazka from {fp}")
        return

    if zak not in zmap:
        logger.warning(f"Zakazka {zak} not found in mapping.")
        return

    trg_dir = zmap[zak] / "pytex/sem"
    trg_dir.mkdir(parents=True, exist_ok=True)
    target = trg_dir / (rename or fp.name)
    if target.exists():
        logger.warning(f"Destination exists, skipping copy: {target}")
        return
    shutil.copy2(fp, target)
    logger.info(f"Copied {fp.name} -> {trg_dir}")


if __name__ == "__main__":
    pass
