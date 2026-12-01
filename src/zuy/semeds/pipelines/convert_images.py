from pathlib import Path
from PIL import Image
from zuy.common.logger import setup_logger
from zuy.semeds.pipelines.paths import image_name

logger = setup_logger(__name__)


def convert_tiff_to_jpg(root: Path, outdir: Path, overwrite: bool = False) -> None:
    """
    Recursively convert all .tif/.tiff images to .jpg
    """
    outdir.mkdir(parents=True, exist_ok=True)
    destinations: dict[Path, Path] = {}
    for f in sorted(root.rglob("*")):
        if f.is_file() and f.suffix.lower() in {".tif", ".tiff"}:
            jpg_path = outdir / image_name(f)
            if jpg_path in destinations:
                raise ValueError(f"Image output collision: {destinations[jpg_path]} and {f}")
            destinations[jpg_path] = f

    for jpg_path, f in destinations.items():
        if jpg_path.exists() and not overwrite:
            logger.info(f"Skipping existing JPG: {jpg_path}")
            continue
        try:
            with Image.open(f) as im:
                rgb = im.convert("RGB")
                rgb.save(jpg_path, "JPEG", quality=95)
            logger.info(f"Converted {f} → {jpg_path}")
        except Exception as e:
            logger.warning(f"Failed to convert {f}: {e}")
