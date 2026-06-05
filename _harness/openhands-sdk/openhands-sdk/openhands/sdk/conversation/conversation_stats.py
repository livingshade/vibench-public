from typing import Any

from pydantic import BaseModel, Field, PrivateAttr, model_serializer

from openhands.sdk.llm.llm_registry import RegistryEvent
from openhands.sdk.llm.utils.metrics import Metrics
from openhands.sdk.logger import get_logger


logger = get_logger(__name__)


class CompactionEvent(BaseModel):
    """Record of a single compaction (condensation) event."""

    timestamp: float = Field(description="Unix timestamp when compaction occurred")
    events_condensed: int = Field(
        default=0, description="Number of events that were condensed"
    )
    context_tokens_before: int = Field(
        default=0, description="Context tokens before compaction"
    )
    context_tokens_after: int = Field(
        default=0, description="Context tokens after compaction"
    )
    reason: str = Field(
        default="", description="Reason for compaction (tokens/events/request)"
    )


class ConversationStats(BaseModel):
    """Track per-LLM usage metrics observed during conversations."""

    usage_to_metrics: dict[str, Metrics] = Field(
        default_factory=dict,
        description="Active usage metrics tracked by the registry.",
    )

    compaction_events: list[CompactionEvent] = Field(
        default_factory=list,
        description="List of compaction events that occurred during the run.",
    )

    peak_context_tokens: int = Field(
        default=0,
        description="Peak context (prompt) tokens observed across all LLM calls.",
    )

    _restored_usage_ids: set[str] = PrivateAttr(default_factory=set)

    @model_serializer(mode="wrap")
    def _serialize_with_context(self, serializer: Any, info: Any) -> dict[str, Any]:
        """Serialize metrics based on context.

        By default, preserves full metrics history including costs,
        response_latencies, and token_usages lists for persistence.

        When context={'use_snapshot': True} is passed, converts Metrics to
        MetricsSnapshot format to minimize payload size for network transmission.

        Args:
            serializer: Pydantic's default serializer
            info: Serialization info containing context

        Returns:
            Dictionary with metrics serialized based on context
        """
        # Get the default serialization
        data = serializer(self)

        # Check if we should use snapshot serialization
        context = info.context if info else None
        use_snapshot = context.get("use_snapshot", False) if context else False

        if use_snapshot and "usage_to_metrics" in data:
            # Replace each Metrics with its snapshot
            usage_to_snapshots = {}
            for usage_id, metrics in self.usage_to_metrics.items():
                snapshot = metrics.get_snapshot()
                usage_to_snapshots[usage_id] = snapshot.model_dump()

            data["usage_to_metrics"] = usage_to_snapshots

        return data

    def get_combined_metrics(self) -> Metrics:
        total_metrics = Metrics()
        for metrics in self.usage_to_metrics.values():
            total_metrics.merge(metrics)
        return total_metrics

    def get_metrics_for_usage(self, usage_id: str) -> Metrics:
        if usage_id not in self.usage_to_metrics:
            raise Exception(f"LLM usage does not exist {usage_id}")

        return self.usage_to_metrics[usage_id]

    def register_llm(self, event: RegistryEvent):
        # Listen for LLM creations and track their metrics
        llm = event.llm
        usage_id = llm.usage_id

        # Usage costs exist but have not been restored yet
        if (
            usage_id in self.usage_to_metrics
            and usage_id not in self._restored_usage_ids
        ):
            llm.restore_metrics(self.usage_to_metrics[usage_id])
            self._restored_usage_ids.add(usage_id)

        # Usage is new, track its metrics
        if usage_id not in self.usage_to_metrics and llm.metrics:
            self.usage_to_metrics[usage_id] = llm.metrics

    def record_compaction(
        self,
        events_condensed: int,
        context_tokens_before: int,
        context_tokens_after: int,
        reason: str = "",
    ) -> None:
        """Record a compaction (condensation) event."""
        import time

        self.compaction_events.append(
            CompactionEvent(
                timestamp=time.time(),
                events_condensed=events_condensed,
                context_tokens_before=context_tokens_before,
                context_tokens_after=context_tokens_after,
                reason=reason,
            )
        )

    def update_peak_context(self, context_tokens: int) -> None:
        """Update peak context tokens if the new value is higher."""
        if context_tokens > self.peak_context_tokens:
            self.peak_context_tokens = context_tokens
