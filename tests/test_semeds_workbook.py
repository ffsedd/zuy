from pathlib import Path

import pandas as pd
import pytest

from zuy.semeds.pipelines.clean_df import clean_df
from zuy.semeds.pipelines.df_split import df_split
from zuy.semeds.pipelines.merge_xlsx import merge_xlsx
from zuy.semeds.pipelines.validate_xlsx import validate_workbook
from zuy.semeds.main import save_sample_outputs


HEADER: list[object] = [
    "Label",
    "O",
    "Fe",
    "Total",
    "Project Path (1)",
    "Project Path (2)",
    "Project Path (3)",
]
ROW: list[object] = [1, 25.0, 40.0, 65.0, "project", "2725_1", "Site 1"]


def workbook(
    path: Path, rows: list[list[object]], extra: list[list[object]] | None = None
) -> None:
    with pd.ExcelWriter(path, engine="openpyxl") as book:
        pd.DataFrame(rows).to_excel(book, sheet_name="Sheet1", index=False, header=False)
        if extra is not None:
            pd.DataFrame(extra).to_excel(book, sheet_name="Other", index=False, header=False)


def test_reconciles_tables_and_mixed_sample_separators(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "data.xlsx"
    workbook(path, [[], [], HEADER, ROW, [2, 20, 50, 70, "project", "2725v1", "Site 1"]])
    assert validate_workbook(path) == {"weight": 2, "oxide": 0}
    merged = merge_xlsx(tmp_path)["weight"]
    cleaned = clean_df(merged)
    assert len(cleaned) == 2
    samples = df_split(cleaned)
    assert sum(map(len, samples.values())) == 2
    monkeypatch.setattr("zuy.semeds.main.plot_correlations_from_tsv", lambda path: None)
    save_sample_outputs(samples, tmp_path / "processed")
    header = (tmp_path / "processed/2725v1.tex").read_text().splitlines()[2]
    assert header.split("&")[0].strip() == ""
    assert "O" in header and "Fe" in header


@pytest.mark.parametrize(
    ("rows", "extra", "message"),
    [
        ([[1, 2], HEADER, ROW], None, "row 1.*outside"),
        ([HEADER, ROW], [["notes"], [1, 2]], "Other.*row 2.*outside"),
        ([["heading"]], None, "no recognized Label"),
        ([HEADER, [1, 2, 3, 5, "project", None, "Site 1"]], None, "row 2.*sample"),
        ([HEADER, [1, "bad", 3, 5, "project", "2725_1", "Site 1"]], None, "row 2.*O.*invalid"),
        ([HEADER, ROW, ROW], None, "row 3.*duplicate"),
        ([HEADER, [None, 2, 3, 5, "project", "2725_1", "Site 1"]], None, "row 2.*label"),
        ([HEADER, [*ROW, 42]], None, "row 2.*without a header"),
    ],
)
def test_rejects_unaccounted_or_invalid_rows(
    tmp_path: Path, rows: list[list[object]], extra: list[list[object]] | None, message: str
) -> None:
    path = tmp_path / "data.xlsx"
    workbook(path, rows, extra)
    with pytest.raises(ValueError, match=message):
        validate_workbook(path)


def test_split_rejects_missing_identifiers() -> None:
    index = pd.MultiIndex.from_tuples([(2725, None, 1)], names=["Zakazka", "Sample", "No"])
    with pytest.raises(ValueError, match="missing"):
        df_split(pd.DataFrame({"O": [1]}, index=index))
