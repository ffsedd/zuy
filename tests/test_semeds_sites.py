from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from zuy.semeds.main import plot_spectra_dir, save_sample_outputs
from zuy.semeds.models import Sample
from zuy.semeds.pipelines.clean_df import clean_df
from zuy.semeds.pipelines.convert_images import convert_tiff_to_jpg
from zuy.semeds.pipelines.copy_result import copy_to_zakazky
from zuy.semeds.pipelines.df_split import df_split
from zuy.semeds.pipelines.merge_xlsx import merge_xlsx
from zuy.semeds.pipelines.paths import sample_site_prefix


def test_site_naming_and_copy_routing(tmp_path: Path) -> None:
    site = tmp_path / "input" / "2725v1" / "Site 1"
    site.mkdir(parents=True)
    assert sample_site_prefix(site) == "2725v1_site1"
    assert sample_site_prefix(site.parent) == "2725v1"
    spectrum = site / "1.msa"
    spectrum.write_text("spectrum")
    target_root = tmp_path / "job"
    copy_to_zakazky(spectrum, {2725: target_root}, rename="2725v1_site1_1.msa")
    target = target_root / "pytex/sem/2725v1_site1_1.msa"
    assert target.read_text() == "spectrum"
    spectrum.write_text("different")
    copy_to_zakazky(spectrum, {2725: target_root}, rename=target.name)
    assert target.read_text() == "spectrum"


def test_site_images_and_collision(tmp_path: Path) -> None:
    root = tmp_path / "input"
    for site in ("Site 1", "Site 2"):
        directory = root / "2725v1" / site
        directory.mkdir(parents=True)
        Image.new("RGB", (2, 2)).save(directory / "2725v1.tiff")
    out = root / "processed"
    convert_tiff_to_jpg(root, out)
    assert {p.name for p in out.iterdir()} == {"2725v1_site1.jpg", "2725v1_site2.jpg"}
    Image.new("RGB", (2, 2)).save(root / "2725v1" / "Site 1" / "2725v1.tif")
    with pytest.raises(ValueError, match="collision"):
        convert_tiff_to_jpg(root, out, overwrite=True)


def test_multisite_duplicate_spots_are_distinct(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    headers = [
        "Label",
        "O",
        "Fe",
        "Total",
        "Project Path (1)",
        "Project Path (2)",
        "Project Path (3)",
    ]
    rows = [
        headers,
        [1, 25, 30, 55, "project", "2725_1", "Site 1"],
        [1, 20, 40, 60, "project", "2725_1", "Site 2"],
    ]
    pd.DataFrame(rows).to_excel(tmp_path / "data.xlsx", index=False, header=False)
    samples = df_split(clean_df(merge_xlsx(tmp_path)["weight"]))
    assert len(samples[Sample(2725, 1)]) == 2
    monkeypatch.setattr("zuy.semeds.main.plot_correlations_from_tsv", lambda path: None)
    save_sample_outputs(samples, tmp_path / "processed")
    tsv = pd.read_csv(tmp_path / "processed/2725v1.tsv", sep="\t")
    assert list(tsv["Site"]) == ["Site 1", "Site 2"]
    assert list(tsv["No"]) == [1, 1]


def test_spectrum_plot_uses_sample_and_site(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    site = tmp_path / "2725v1" / "Site 1"
    site.mkdir(parents=True)
    fixture = Path(__file__).parents[1] / "src/zuy/data/5.msa"
    spectrum = fixture.read_text()
    (site / "1.msa").write_text(spectrum)
    (site / "2.msa").write_text(spectrum.replace("#TITLE       : 5", "#TITLE       : Spot A"))
    (site / "3.msa").write_text(spectrum.replace("#TITLE       : 5", "#TITLE       : 5.5"))
    from matplotlib import pyplot as plt

    savefig = plt.savefig

    def check_legend(*args, **kwargs):
        assert [text.get_text() for text in plt.gca().get_legend().get_texts()] == [
            "5",
            "Spot A",
            "5.5",
        ]
        savefig(*args, **kwargs)

    monkeypatch.setattr(plt, "savefig", check_legend)
    plot_spectra_dir(site)
    assert (site / "2725v1_site1_spectra.pdf").is_file()
