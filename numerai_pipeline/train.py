"""Train LightGBM, validate per-era, and package ``predict()`` for upload."""

from __future__ import annotations

import logging
from pathlib import Path

import cloudpickle
import pandas as pd

from .config import Config
from .data import load_feature_set
from .model import DEFAULT_PARAMS, build_model
from .validate import per_era_correlation, summarize

logger = logging.getLogger(__name__)


def _load_train(data_dir: Path, features: list[str], era_step: int) -> pd.DataFrame:
    """Load only the needed columns; optionally thin out eras to save memory."""
    logger.info("Loading train.parquet (subset of columns)")
    df = pd.read_parquet(
        data_dir / "train.parquet", columns=features + ["era", "target"]
    )
    if era_step > 1:
        eras = sorted(df["era"].unique())
        keep = set(eras[::era_step])
        df = df[df["era"].isin(keep)]
        logger.info("Subsampled every %dth era -> %d eras", era_step, len(keep))
    return df.dropna(subset=["target"])


def train_and_package(
    config: Config,
    *,
    era_step: int = 4,
    holdout_eras: int = 15,
    params: dict[str, object] | None = None,
    output: Path | None = None,
) -> tuple[Path, dict[str, float]]:
    """Fit the model, validate on held-out eras, and pickle a ``predict()`` fn.

    Returns the path to the pickled function and the validation metrics. The
    pickled function is exactly what Numerai runs in its cloud every round
    (see :mod:`numerai_pipeline.submit`).
    """
    features = load_feature_set(config.data_dir, config.feature_set)
    df = _load_train(config.data_dir, features, era_step)

    # Time-based holdout: validate on the most recent eras, never random rows.
    eras = sorted(df["era"].unique())
    val_eras = set(eras[-holdout_eras:])
    train_df = df[~df["era"].isin(val_eras)]
    val_df = df[df["era"].isin(val_eras)].copy()
    logger.info(
        "Train %d rows / holdout %d rows (%d eras)",
        len(train_df),
        len(val_df),
        len(val_eras),
    )

    model = build_model(params)
    logger.info("Fitting LightGBM with params: %s", params or DEFAULT_PARAMS)
    model.fit(train_df[features], train_df["target"])

    val_df["prediction"] = model.predict(val_df[features])
    metrics = summarize(per_era_correlation(val_df, "prediction", "target"))
    logger.info(
        "Validation per-era CORR: mean=%.4f std=%.4f sharpe=%.2f (%d eras)",
        metrics["mean"],
        metrics["std"],
        metrics["sharpe"],
        metrics["eras"],
    )

    def predict(
        live_features: pd.DataFrame, live_benchmark_models: pd.DataFrame
    ) -> pd.DataFrame:
        """Run every round by Numerai: rank model scores into [0, 1]."""
        preds = model.predict(live_features[features])
        ranked = pd.Series(preds, index=live_features.index).rank(pct=True)
        return ranked.to_frame("prediction")

    output = output or (config.data_dir / "predict.pkl")
    output.write_bytes(cloudpickle.dumps(predict))
    logger.info(
        "Pickled predict() -> %s (%.1f MB)", output, output.stat().st_size / 1e6
    )
    return output, metrics
