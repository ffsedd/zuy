from typing import Dict
import pandas as pd  # type: ignore

from zuy.semeds.models import Sample
from zuy.semeds.pipelines.paths import site_identity


def df_split(
    df: pd.DataFrame,
) -> Dict[Sample, pd.DataFrame]:
    """
    Given df indexed by ['Zakazka','Sample','No'], return a dict
    mapping each (Zakazka, Sample, No) to its sub‑DataFrame.
    """
    # quick sanity checks
    if not isinstance(df.index, pd.MultiIndex):
        raise ValueError(
            f"DataFrame must have a MultiIndex ['Zakazka', 'Sample', 'No']. It is: {df.index}"
        )
    if df.index.names != ["Zakazka", "Sample", "No"]:
        raise ValueError(
            f"Expected MultiIndex names ['Zakazka', 'Sample', 'No'], got {df.index.names}"
        )
    if df.index.to_frame(index=False).isna().any().any():
        raise ValueError("Cannot split measurement rows with missing Zakazka, Sample, or No")
    identity = df.index.to_frame(index=False)
    if "Site" in df.columns:
        identity["Site"] = df["Site"].fillna("").map(site_identity).to_numpy()
    if identity.duplicated().any():
        raise ValueError("Cannot split duplicate measurement identifiers")

    out: Dict[Sample, pd.DataFrame] = {}

    # groupby on all levels yields tuples matching that order
    for (zak, samp), sub in df.groupby(level=["Zakazka", "Sample"]):
        if "Site" in sub:
            sites = sub["Site"].fillna("").map(site_identity)
            if sites.nunique() > 1 and (sites == "").any():
                raise ValueError(f"Sample {zak}v{samp} mixes missing and specified sites")
        # drop columns that are all NaN
        sub_clean = sub.dropna(axis=1, how="all").copy()
        # optional: ensure numeric where reasonable
        metadata = [name for name in ("source_file", "Site", "Project") if name in sub_clean]
        columns = sub_clean.columns.difference(metadata)
        sub_clean.loc[:, columns] = sub_clean.loc[:, columns].apply(pd.to_numeric, errors="coerce")
        key = Sample(int(zak), int(samp))
        out[key] = sub_clean.copy()

    if sum(len(group) for group in out.values()) != len(df):
        raise ValueError("Measurement row count changed while splitting samples")

    return out
