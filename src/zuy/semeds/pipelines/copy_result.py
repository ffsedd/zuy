import shutil
from pathlib import Path
from typing import Dict, Optional
from zuy.common.logger import setup_logger
import re

logger = setup_logger(__name__)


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
