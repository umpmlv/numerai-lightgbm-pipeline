"""Submit to Numerai via Model Upload (cloud auto-submit) or a one-off CSV."""

from __future__ import annotations

import logging
from pathlib import Path

from numerapi import NumerAPI

logger = logging.getLogger(__name__)


def upload_model(
    napi: NumerAPI,
    pickle_path: Path,
    model_id: str,
    data_version: str,
    docker_image: str = "Python 3.12",
) -> str:
    """Upload a pickled ``predict()`` so Numerai runs it automatically.

    After this, Numerai re-runs the function in its own cloud for every new
    round — no local machine needs to stay online. Returns the upload id.
    """
    logger.info(
        "Uploading model %s (%s, %s)", pickle_path.name, data_version, docker_image
    )
    upload_id = napi.model_upload(
        str(pickle_path),
        model_id=model_id,
        data_version=data_version,
        docker_image=docker_image,
    )
    logger.info("Model uploaded: upload_id=%s", upload_id)
    return upload_id


def submit_predictions_csv(napi: NumerAPI, csv_path: Path, model_id: str) -> str:
    """Upload a single round's predictions CSV (one-off, no auto-submit)."""
    logger.info("Uploading predictions %s", csv_path.name)
    submission_id = napi.upload_predictions(str(csv_path), model_id=model_id)
    logger.info("Predictions uploaded: submission_id=%s", submission_id)
    return submission_id
