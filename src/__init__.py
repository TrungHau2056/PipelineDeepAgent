"""Fixed test-generation pipeline: analyze -> generate -> fix -> coverage (-> solve -> generate ...)."""

from src.pipeline import create_pipeline

__all__ = ["create_pipeline"]
