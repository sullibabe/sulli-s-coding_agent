from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from .models import FailureEvent


@dataclass(frozen=True, slots=True)
class FailureCluster:
    key: str
    primary_reason: str
    suspected_component: str
    events: tuple[FailureEvent, ...]
    average_score: float

    @property
    def count(self) -> int:
        return len(self.events)

    def objective(self) -> str:
        categories = sorted({event.category for event in self.events})
        failed_metrics = sorted({name for event in self.events for name in event.failed_metrics})
        evidence = [str(event.evidence.get("message", ""))[:300] for event in self.events[:3]]
        return (
            "Improve the coding-agent harness for a repeated failure cluster.\n"
            f"Reason: {self.primary_reason}\n"
            f"Suspected component: {self.suspected_component}\n"
            f"Occurrences: {self.count}; categories: {', '.join(categories)}\n"
            f"Failed metrics: {', '.join(failed_metrics) or 'runtime failure'}\n"
            f"Bounded evidence: {evidence}\n\n"
            "Fix root production behavior. Do not modify tests, benchmark task definitions, "
            "private evaluator data, safety policy, or approval requirements. Produce a minimal "
            "candidate unified diff and preserve all public interfaces."
        )


class FailureAnalyzer:
    """Deterministically groups repeated, product-caused failures.

    Environment failures such as an unavailable Docker daemon, API rate limit,
    or user refusal are excluded because changing Agent code cannot repair them.
    """

    def __init__(self, *, min_repeated_failures: int = 3, max_events: int = 100) -> None:
        self.min_repeated_failures = min_repeated_failures
        self.max_events = max_events

    def cluster(self, events: list[FailureEvent]) -> list[FailureCluster]:
        eligible = [
            event
            for event in events
            if event.eligible_for_improvement
            and not event.environment_failure
            and event.resolved_by_proposal is None
        ]
        eligible.sort(key=lambda event: event.created_at, reverse=True)

        grouped: dict[tuple[str, str], list[FailureEvent]] = defaultdict(list)
        for event in eligible[: self.max_events]:
            grouped[(event.primary_reason, event.suspected_component)].append(event)

        clusters: list[FailureCluster] = []
        for (reason, component), items in grouped.items():
            if len(items) < self.min_repeated_failures:
                continue
            clusters.append(
                FailureCluster(
                    key=f"{reason}:{component}",
                    primary_reason=reason,
                    suspected_component=component,
                    events=tuple(items),
                    average_score=round(sum(item.score for item in items) / len(items), 4),
                )
            )
        return sorted(clusters, key=lambda item: (-item.count, item.average_score, item.key))

