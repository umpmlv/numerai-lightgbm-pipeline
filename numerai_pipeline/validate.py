"""Honest, era-aware validation metric (Numerai-style per-era correlation)."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def per_era_correlation(
    df: pd.DataFrame,
    pred_col: str,
    target_col: str,
    era_col: str = "era",
) -> pd.Series:
    """Per-era correlation between ranked predictions and the target.

    Numerai scores each era (a single point in time) independently, so the
    honest metric is the *mean of per-era correlations* — never a single number
    pooled across all rows, which would leak cross-era structure and look far
    better than live performance.
    """

    def _corr(group: pd.DataFrame) -> float:
        ranked = group[pred_col].rank(pct=True)
        return float(np.corrcoef(ranked, group[target_col])[0, 1])

    return df.groupby(era_col).apply(_corr)


def summarize(corrs: pd.Series) -> dict[str, float]:
    """Reduce a series of per-era correlations to mean / std / Sharpe / count."""
    mean = float(corrs.mean())
    std = float(corrs.std())
    return {
        "mean": mean,
        "std": std,
        "sharpe": mean / std if std else float("nan"),
        "eras": int(corrs.size),
    }
