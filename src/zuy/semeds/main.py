import argparse
import re
from pathlib import Path
from typing import Dict, Set

import natsort  # type: ignore
import pandas as pd  # type: ignore
from cycler import cycler  # type: ignore
from matplotlib import pyplot as plt  # type: ignore
from matplotlib.ticker import MultipleLocator  # type: ignore

from zuy.common.dftools import save_formatted_xlsx
from zuy.common.logger import setup_logger
from zuy.common.zlib import find_zakazky_dir, zak_dict
from zuy.semeds.models import Sample
from zuy.semeds.pipelines.rename_files_and_dirs import rename_files_and_dirs
from zuy.semeds.pipelines.convert_images import convert_tiff_to_jpg
from zuy.semeds.pipelines.clean_df import clean_df
from zuy.semeds.pipelines.convert_spectra import convert_gli_txt_spectra_to_msa
from zuy.semeds.pipelines.df_split import df_split
from zuy.semeds.pipelines.merge_xlsx import merge_xlsx
from zuy.semeds.plot_element_correlations import plot_correlations_from_tsv
from zuy.semeds.pipelines.copy_result import copy_to_zakazky, create_layer_map
from zuy.semeds.pipelines.paths import sample_site_prefix, site_identity
from zuy.common.xlsxtools import (
    # freeze_header_and_first_col,
    # set_column_widths_mm,
    write_xlsx_formatted,
)
from zuy.spectrum.io import parse_msa_file
from zuy.spectrum.plotting import plot_spectrum
from zuy.spectrum.processing import tidy_spectrum
from zuy.spectrum.square_root_scale import register_sqrt_scale

register_sqrt_scale()

logger = setup_logger(__name__)

# Matplotlib style
propcy = cycler("linestyle", ["-", "--", ":", "-."]) * plt.rcParams["axes.prop_cycle"]
plt.rc("axes", prop_cycle=propcy)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Process SEM/EDS results from GLI.")
    parser.add_argument(
        "src", type=Path, help="Directory with XLSX and spectra files", default="."
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing files")
    parser.add_argument("--copy", action="store_true", help="Copy results to zakazka directories")
    return parser.parse_args()


# --- XLSX pipeline ---
def merge_and_clean_xlsx(root: Path, outdir: Path, overwrite: bool = False) -> pd.DataFrame:
    outdir.mkdir(parents=True, exist_ok=True)

    # Merge
    merged_path = outdir / "weight_merged.xlsx"
    merged = merge_xlsx(root)
    df = merged["weight"]
    if merged_path.exists() and not overwrite:
        logger.warning(f"Existing {merged_path} was not updated; using freshly validated input")
    else:
        # df.to_excel(merged_path, index=False)
        # set_column_widths_mm(
        #     merged_path,
        #     default_mm=10.0,
        #     special={1: 30.0},
        # )
        # freeze_header_and_first_col(merged_path)
        write_xlsx_formatted(
            df,
            merged_path,
            index=False,
            col_widths_mm=9.0,
            special_widths_mm={2: 30.0},
            freeze=(1, 3),
        )
        logger.info(f"Merged XLSX saved: {merged_path} ({df.shape})")

    # Clean
    clean_path = outdir / "weight_clean.xlsx"
    df_clean = clean_df(df.copy())
    if len(df_clean) != len(df):
        raise ValueError(f"Cleaning lost rows: {len(df)} before, {len(df_clean)} after")
    if clean_path.exists() and not overwrite:
        logger.warning(f"Existing {clean_path} was not updated; using freshly validated input")
    else:
        # df_clean.to_excel(clean_path)
        # set_column_widths_mm(
        #     merged_path,
        #     default_mm=10.0,
        #     special={3: 15.0},
        # )
        # freeze_header_and_first_col(clean_path)
        write_xlsx_formatted(
            df_clean,
            clean_path,
            index=True,
            col_widths_mm=9.0,
            freeze=(1, 3),
        )
        logger.info(f"Cleaned XLSX saved: {clean_path} ({df_clean.shape})")

    return df_clean


# --- Save sample outputs ---
def save_sample_outputs(
    samples: Dict[Sample, pd.DataFrame], outdir: Path, overwrite: bool = False
) -> None:
    outdir.mkdir(exist_ok=True, parents=True)
    for sample, df in samples.items():
        name = f"{sample.zakazka}v{sample.sample_no}"
        xls_path = outdir / f"{name}.xls"
        if not xls_path.exists() or overwrite:
            save_formatted_xlsx(xls_path, {"results": df}, widths=[(0, 50, 5)])
            df2 = df.droplevel(["Zakazka", "Sample"])
            if df2["Site"].fillna("").map(site_identity).nunique() > 1:
                df2 = df2.set_index("Site", append=True).reorder_levels(["Site", "No"])
            else:
                df2 = df2.drop(columns=["Site"])
            df2 = df2.drop(columns=["source_file", "Project"])
            (outdir / f"{name}.tex").write_text(
                re.sub(r" &", "\t&", df2.fillna("").to_latex(float_format="%.1f"))
            )
            df2.to_csv(outdir / f"{name}.tsv", sep="\t", index=True, float_format="%.1f")
            plot_correlations_from_tsv(outdir / f"{name}.tsv")
        else:
            logger.info(f"Skipped sample {name} (exists, no overwrite)")


# --- Spectra plotting ---
def plot_spectra_dir(dpath: Path, overwrite: bool = False, smooth_window: int = 5) -> None:
    """Load, tidy (smooth + baseline), and plot all .msa spectra in a directory."""
    msa_files = natsort.natsorted(dpath.glob("*.msa"), key=str)
    if not msa_files:
        return

    prefix = sample_site_prefix(dpath)
    out_pdf = dpath / f"{prefix}_spectra.pdf"
    if out_pdf.exists() and not overwrite:
        logger.info(f"Skipped existing plot: {out_pdf.name}")
        return

    fig, ax = plt.subplots(figsize=(14, 4.9))
    for f in msa_files:
        s = parse_msa_file(f)
        s_tidy = tidy_spectrum(s, smooth_window=smooth_window)
        title = s_tidy.metadata.get("TITLE")
        if isinstance(title, float) and title.is_integer():
            s_tidy.metadata["TITLE"] = str(int(title))
        plot_spectrum(s_tidy, ax=ax, mph_perc=0.1, mpd=2, thl_perc=0.03)

    ax.set_title(prefix)
    ax.set_xlabel("Energy (keV)")
    ax.set_ylabel("Counts")
    ax.set_yscale("sqrt")  # type: ignore
    ax.set_xlim(0, 14)
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.grid(True)
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(out_pdf, dpi=300)
    plt.close(fig)
    logger.info(f"Saved spectra plot: {out_pdf}")


# --- Main pipeline ---
def main() -> None:
    args = parse_args()
    root = args.src.resolve()
    outdir = root / "processed"
    zak_dir = find_zakazky_dir()
    zmap = zak_dict(zak_dir)

    rename_files_and_dirs(root)
    convert_tiff_to_jpg(root, outdir, overwrite=args.overwrite)

    df_clean = merge_and_clean_xlsx(root, outdir, args.overwrite)
    samples = df_split(df_clean)
    logger.info(f"Split into {len(samples)} samples")

    save_sample_outputs(samples, outdir, args.overwrite)
    convert_gli_txt_spectra_to_msa(root)

    spectra_dirs: Set[Path] = {f.parent for f in root.rglob("*.msa")}
    for d in spectra_dirs:
        plot_spectra_dir(d, args.overwrite)

    if args.copy:
        logger.info("Copying results to zakazka directories...")

        for zak in sorted({sample.zakazka for sample in samples}):
            create_layer_map(zak, zmap, df_clean)

        for d in [outdir] + list(spectra_dirs):
            for fp in d.iterdir():
                if fp.suffix.lower() in {".xls", ".tex", ".tsv", ".pdf", ".png", ".jpg"}:
                    copy_to_zakazky(fp, zmap)
                elif fp.suffix.lower() == ".msa":
                    copy_to_zakazky(fp, zmap, rename=f"{sample_site_prefix(d)}_{fp.name}")
    else:
        logger.info("Copy flag not set, skipping copy.")


if __name__ == "__main__":
    main()
