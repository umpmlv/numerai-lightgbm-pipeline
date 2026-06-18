"""LightGBM model definition (Numerai-style gradient-boosted regressor)."""

from __future__ import annotations

import lightgbm as lgb

# A conservative, widely used Numerai baseline: many shallow trees, a slow
# learning rate, and heavy per-tree column subsampling. The target is extremely
# noisy and low-signal, so the whole configuration is biased hard towards
# regularisation to avoid overfitting.
DEFAULT_PARAMS: dict[str, object] = {
    "n_estimators": 2000,
    "learning_rate": 0.01,
    "max_depth": 5,
    "num_leaves": 31,
    "colsample_bytree": 0.1,
    "n_jobs": -1,
    "verbose": -1,
}


def build_model(params: dict[str, object] | None = None) -> lgb.LGBMRegressor:
    """Construct the LightGBM regressor with baseline (or overridden) params."""
    return lgb.LGBMRegressor(**(params or DEFAULT_PARAMS))
