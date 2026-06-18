"""Dataset download and feature-set loading via ``numerapi``.

The Numerai dataset is licensed and large, so it is never committed — it is
pulled on demand into a local (git-ignored) ``data/`` directory.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from numerapi import NumerAPI

logger = logging.getLogger(__name__)

# Splits needed for a full train / validate / submit cycle.
DEFAULT_SPLITS: tuple[str, ...] = ("train", "validation", "live")


def download_datasets(
    napi: NumerAPI,
    version: str,
    data_dir: Path,
    splits: tuple[str, ...] = DEFAULT_SPLITS,
) -> None:
    """Download ``features.json`` plus the requested parquet splits."""
    data_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s/features.json", version)
    napi.download_dataset(f"{version}/features.json", str(data_dir / "features.json"))
    for split in splits:
        target = data_dir / f"{split}.parquet"
        logger.info("Downloading %s/%s.parquet -> %s", version, split, target)
        napi.download_dataset(f"{version}/{split}.parquet", str(target))


def load_feature_set(data_dir: Path, name: str) -> list[str]:
    """Return the list of feature column names for a named feature set.

    Numerai ships several nested feature sets (e.g. ``small``, ``medium``,
    ``all``) inside ``features.json``; picking one is the main lever on the
    bias/variance and memory trade-off.
    """
    meta = json.loads((data_dir / "features.json").read_text())
    sets = meta["feature_sets"]
    if name not in sets:
        available = ", ".join(sorted(sets))
        raise KeyError(f"Feature set '{name}' not found. Available: {available}")
    features = list(sets[name])
    logger.info("Feature set '%s': %d features", name, len(features))
    return features
