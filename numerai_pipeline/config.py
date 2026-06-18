"""Runtime configuration, loaded entirely from environment variables.

Secrets (API keys, model id) are never hardcoded — they come from the
environment (optionally via a local ``.env`` file) so they stay out of version
control. See ``.env.example`` for the full list.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

try:  # python-dotenv is convenient but optional
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - fallback when dotenv is absent

    def load_dotenv(*_args: object, **_kwargs: object) -> bool:
        return False


logger = logging.getLogger(__name__)

DEFAULT_DATA_VERSION = "v5.2"
DEFAULT_FEATURE_SET = "all"
DEFAULT_DATA_DIR = Path("data")


@dataclass(frozen=True)
class Config:
    """Resolved configuration for one pipeline run."""

    public_id: str | None
    secret_key: str | None
    model_id: str | None
    data_version: str
    feature_set: str
    data_dir: Path

    def require_credentials(self) -> None:
        """Raise if API credentials needed for network calls are missing."""
        missing = [
            name
            for name, value in (
                ("NUMERAI_PUBLIC_ID", self.public_id),
                ("NUMERAI_SECRET_KEY", self.secret_key),
            )
            if not value
        ]
        if missing:
            raise RuntimeError(
                f"Missing required environment variables: {', '.join(missing)}. "
                "Copy .env.example to .env and fill them in."
            )

    def require_model_id(self) -> None:
        """Raise if the model slot id needed for upload is missing."""
        if not self.model_id:
            raise RuntimeError(
                "NUMERAI_MODEL_ID is required for model upload. Set it in your .env."
            )


def load_config() -> Config:
    """Build a :class:`Config` from the environment (loads ``.env`` if present)."""
    load_dotenv()
    return Config(
        public_id=os.environ.get("NUMERAI_PUBLIC_ID"),
        secret_key=os.environ.get("NUMERAI_SECRET_KEY"),
        model_id=os.environ.get("NUMERAI_MODEL_ID"),
        data_version=os.environ.get("NUMERAI_DATA_VERSION", DEFAULT_DATA_VERSION),
        feature_set=os.environ.get("NUMERAI_FEATURE_SET", DEFAULT_FEATURE_SET),
        data_dir=Path(os.environ.get("NUMERAI_DATA_DIR", str(DEFAULT_DATA_DIR))),
    )
