"""Controlled, offline self-improvement workflow for the coding-agent harness."""

from .analyzer import FailureCluster, FailureAnalyzer
from .collector import FailureCollector
from .cycle import ImprovementCycle, ImprovementCycleResult
from .models import FailureEvent, ImprovementProposal, ProposalStatus
from .store import ImprovementStore

__all__ = [
    "FailureAnalyzer",
    "FailureCluster",
    "FailureCollector",
    "FailureEvent",
    "ImprovementCycle",
    "ImprovementCycleResult",
    "ImprovementProposal",
    "ImprovementStore",
    "ProposalStatus",
]
