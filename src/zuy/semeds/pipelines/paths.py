"""Names for sample and site outputs."""

import re
from pathlib import Path

_SAMPLE = re.compile(r"\d{4}v\d{1,2}", re.IGNORECASE)
_SITE = re.compile(r"site\s*(\d+)", re.IGNORECASE)


def site_identity(value: object) -> str:
    text = str(value).strip().casefold()
    match = _SITE.fullmatch(text)
    return f"site{int(match[1])}" if match else text


def sample_site_prefix(directory: Path) -> str:
    """Return the historical sample name or sample plus site for a site directory."""
    if _SAMPLE.fullmatch(directory.name):
        return directory.name
    site = _SITE.fullmatch(directory.name)
    if site and _SAMPLE.fullmatch(directory.parent.name):
        return f"{directory.parent.name}_site{int(site[1])}"
    return directory.name


def image_name(path: Path) -> str:
    prefix = sample_site_prefix(path.parent)
    if prefix != path.parent.name:
        if path.stem.casefold() == path.parent.parent.name.casefold():
            return f"{prefix}.jpg"
        return f"{prefix}_{path.stem}.jpg"
    return f"{path.stem}.jpg"
