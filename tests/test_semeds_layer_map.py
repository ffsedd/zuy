import importlib
from argparse import Namespace
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

from zuy.semeds.pipelines import copy_result


def test_copy_creates_layer_maps_without_overwriting(tmp_path: Path, monkeypatch) -> None:
    semeds = importlib.import_module("zuy.semeds.main")
    source = tmp_path / "export"
    source.mkdir()
    jobs = {2713: tmp_path / "job1", 2725: tmp_path / "job2"}
    args = Namespace(src=source, copy=False, overwrite=True)
    monkeypatch.setattr(semeds, "parse_args", lambda: args)
    monkeypatch.setattr(semeds, "find_zakazky_dir", lambda: tmp_path)
    monkeypatch.setattr(semeds, "zak_dict", lambda _: jobs)
    monkeypatch.setattr(semeds, "rename_files_and_dirs", lambda _: None)
    monkeypatch.setattr(semeds, "convert_tiff_to_jpg", lambda *a, **k: None)
    measurements = pd.DataFrame(
        [
            ("2713", "1", 1, "Site 1", "151226.xlsx"),
            ("2713", "1", 1, "Site 2", "151226.xlsx"),
            ("2713", "1", 2, "Site 1", "151226.xlsx"),
            ("2713", "2", 1, None, "161226.xlsx"),
            ("2725", "1", 1, "Site 1", "151226.xlsx"),
            ("9999", "1", 1, "Site 1", "151226.xlsx"),
        ],
        columns=["Zakazka", "Sample", "No", "Site", "source_file"],
    ).set_index(["Zakazka", "Sample", "No"])
    monkeypatch.setattr(semeds, "merge_and_clean_xlsx", lambda *a: measurements)
    monkeypatch.setattr(semeds, "save_sample_outputs", lambda *a: None)
    monkeypatch.setattr(semeds, "convert_gli_txt_spectra_to_msa", lambda _: None)
    warnings = []
    monkeypatch.setattr(copy_result.logger, "warning", warnings.append)

    semeds.main()
    assert not jobs[2713].exists()

    args.copy = True
    (source / "processed").mkdir()
    semeds.main()
    paths = [job / "pytex/sem/eds_layer_map.xlsx" for job in jobs.values()]
    for path in paths:
        workbook = load_workbook(path)
        sheet = workbook.active
        assert [cell.value for cell in sheet[1]] == [
            "Export",
            "Sample",
            "Site",
            "Spot",
            "Layer",
            "Color",
            "Status",
            "Note",
        ]
        assert all(
            cell.value is None for row in sheet.iter_rows(min_row=2, min_col=5) for cell in row
        )
    sheet = load_workbook(paths[0]).active
    assert list(sheet.values)[1:] == [
        ("151226.xlsx", 1, "Site 1", 1, None, None, None, None),
        ("151226.xlsx", 1, "Site 2", 1, None, None, None, None),
        ("151226.xlsx", 1, "Site 1", 2, None, None, None, None),
        ("161226.xlsx", 2, None, 1, None, None, None, None),
    ]
    assert next(iter(sheet.tables.values())).ref == "A1:H5"
    rules = {
        str(key.sqref): sheet.conditional_formatting[key][0]
        for key in sheet.conditional_formatting
    }
    assert rules["A2:A5"].formula == ['AND(ROW()>2,A2<>"",A2=A1)']
    assert rules["B2:B5"].formula == ['AND(ROW()>2,B2<>"",B2=B1,A2=A1)']
    assert rules["C2:C5"].formula == ['AND(ROW()>2,C2<>"",C2=C1,B2=B1,A2=A1)']
    assert all(rule.dxf.font.color.rgb == "FFB3B3B3" for rule in rules.values())
    sheet = load_workbook(paths[1]).active
    assert list(sheet.values)[1:] == [("151226.xlsx", 1, "Site 1", 1, None, None, None, None)]
    assert next(iter(sheet.tables.values())).ref == "A1:H2"
    assert any("9999" in warning for warning in warnings)

    workbook = load_workbook(paths[0])
    workbook.active["E2"] = "paint"
    workbook.save(paths[0])
    original = paths[0].read_bytes()
    warnings.clear()
    semeds.main()
    assert paths[0].read_bytes() == original
    assert any("Layer map exists" in warning and str(paths[0]) in warning for warning in warnings)
