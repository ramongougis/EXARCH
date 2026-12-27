# Copyright 2025-2026 Ramon Gougis
# Licensed under the Apache License, Version 2.0

"""EXARCH planar externalization, fixed copy deletion, and morphological realization."""

from .externalize import AgreePercolator, MorphologyHarmonizer, PhaseExternalizer, ResidueBridge, infer_gender_hint

__all__ = [
    "AgreePercolator",
    "PhaseExternalizer",
    "MorphologyHarmonizer",
    "ResidueBridge",
    "infer_gender_hint",
]
