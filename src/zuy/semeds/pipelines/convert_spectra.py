from pathlib import Path
from zuy.common.logger import setup_logger

logger = setup_logger(__name__)


def convert_gli_txt_spectra_to_msa(base_path: Path) -> None:
    """
    Convert all spectra .txt files starting with digits in base_path (recursive)
    to standard .msa files (keeping '#SIGNALTYPE : EDS' intact).
    Original .txt files are renamed to .bak after conversion.
    """
    fpaths = sorted(
        f
        for f in base_path.rglob("*")
        if f.is_file() and f.suffix.lower() == ".txt" and f.stem and f.stem[0].isdigit()
    )
    if not fpaths:
        logger.warning(f"No .txt spectra found in {base_path}")
        return

    for in_fpath in fpaths:
        out_fpath = in_fpath.with_suffix(".msa")

        if out_fpath.exists():
            logger.info(f"Skipping existing .msa file: {out_fpath}")
            continue

        try:
            data = in_fpath.read_bytes()
            if not data.lstrip().upper().startswith(b"#FORMAT"):
                logger.debug(f"Skipping non-spectrum text file: {in_fpath}")
                continue
            text = data.decode("utf-8")
        except Exception as e:
            logger.error(f"Failed to read {in_fpath}: {e}")
            continue

        try:
            out_fpath.write_text(text, encoding="utf-8")
            backup_file = in_fpath.with_suffix(".bak")
            in_fpath.replace(backup_file)  # Overwrites if .bak already exists
            logger.info(f"Converted {in_fpath} -> {out_fpath} (backup: {backup_file})")
        except Exception as e:
            logger.error(f"Failed to convert {in_fpath}: {e}")
