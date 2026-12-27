# Copyright 2025-2026 Ramon Gougis
# Licensed under the Apache License, Version 2.0

"""EXARCH pure-CPU Hopf-algebraic subtree index, Gibbs-Boltzmann kernels, and derivation orchestrator."""

from .clause_assembler import AssembledSentence, HopfClauseAssembler, PhasePiece
from .federated import FederatedHopfEngine, ShardEntry
from .hopf_markov import (
    DerivationConfig,
    HopfRecombinationKernel,
    HopfTransitionKernel,
    SpliceCandidate,
    TransitionCandidate,
)
from .orchestrator import AlgebraicDerivationEngine, GeneratedSentence
from .subtree_index import (
    DonorConstituent,
    HopfSubtreeIndex,
    IndexedSentence,
    PromptAnalysis,
    constituent_slot_signature,
)

__all__ = [
    "DerivationConfig",
    "TransitionCandidate",
    "SpliceCandidate",
    "HopfTransitionKernel",
    "HopfRecombinationKernel",
    "DonorConstituent",
    "IndexedSentence",
    "PromptAnalysis",
    "HopfSubtreeIndex",
    "constituent_slot_signature",
    "GeneratedSentence",
    "AlgebraicDerivationEngine",
]
