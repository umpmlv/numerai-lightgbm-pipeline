"""A small, honest end-to-end Numerai tournament pipeline.

Stages: download (numerapi) -> train (LightGBM) -> validate (per-era) ->
package predict() -> upload (Model Upload / auto-submit).
"""

__version__ = "0.1.0"
