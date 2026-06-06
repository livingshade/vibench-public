"""Telemetry tracking for vibench agent runs.

Collects and outputs structured telemetry data including:
- Compaction events (count, tokens before/after, duration)
- Peak and cumulative prompt tokens per turn
- End-to-end latency
"""

import json
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class TelemetryTracker:
    """Tracks telemetry for a single agent run."""

    start_time: float = 0.0
    end_time: float = 0.0

    def start(self):
        self.start_time = time.time()

    def stop(self):
        self.end_time = time.time()

    @property
    def e2e_latency_seconds(self) -> float:
        return self.end_time - self.start_time

    def collect(self, conversation) -> dict[str, Any]:
        """Collect telemetry from a completed conversation run.

        Args:
            conversation: A LocalConversation instance after run() completes.

        Returns:
            Dictionary with all telemetry data.
        """
        stats = conversation.conversation_stats
        combined_metrics = stats.get_combined_metrics()

        # Compaction events
        compaction_data = []
        for evt in stats.compaction_events:
            compaction_data.append({
                "timestamp": evt.timestamp,
                "events_condensed": evt.events_condensed,
                "context_tokens_before": evt.context_tokens_before,
                "context_tokens_after": evt.context_tokens_after,
                "reason": evt.reason,
            })

        # Compaction time: sum of condenser LLM latencies
        compaction_time_seconds = 0.0
        condenser_metrics = stats.usage_to_metrics.get("condenser")
        if condenser_metrics:
            compaction_time_seconds = sum(
                lat.latency for lat in condenser_metrics.response_latencies
            )

        # Per-turn prompt token data from agent metrics
        agent_metrics = stats.usage_to_metrics.get("agent")
        per_turn_prompt_tokens = []
        cumulative_prompt_tokens = 0
        peak_prompt_tokens = 0

        if agent_metrics:
            for usage in agent_metrics.token_usages:
                cumulative_prompt_tokens += usage.prompt_tokens
                peak_prompt_tokens = max(
                    peak_prompt_tokens, usage.prompt_tokens
                )
                per_turn_prompt_tokens.append({
                    "prompt_tokens": usage.prompt_tokens,
                    "completion_tokens": usage.completion_tokens,
                    "cache_read_tokens": usage.cache_read_tokens,
                    "cumulative_prompt_tokens": cumulative_prompt_tokens,
                    "response_id": usage.response_id,
                })

        # E2E latency
        e2e_latency = self.e2e_latency_seconds

        # Response latencies from agent
        response_latencies = []
        if agent_metrics:
            response_latencies = [
                {"latency": lat.latency, "response_id": lat.response_id}
                for lat in agent_metrics.response_latencies
            ]

        telemetry = {
            "e2e_latency_seconds": round(e2e_latency, 3),
            "total_turns": len(per_turn_prompt_tokens),
            "compaction": {
                "count": len(compaction_data),
                "total_compaction_time_seconds": round(
                    compaction_time_seconds, 3
                ),
                "events": compaction_data,
            },
            "tokens": {
                "peak_prompt_tokens": peak_prompt_tokens,
                "cumulative_prompt_tokens": cumulative_prompt_tokens,
                "per_turn": per_turn_prompt_tokens,
            },
            "response_latencies": response_latencies,
        }

        return telemetry

    def dump(self, conversation, output_path: str = "/agent-traces/telemetry.json"):
        """Collect and write telemetry to a JSON file.

        Args:
            conversation: A LocalConversation instance after run() completes.
            output_path: Path to write the telemetry JSON file.
        """
        telemetry = self.collect(conversation)
        with open(output_path, "w") as f:
            json.dump(telemetry, f, indent=2)
        print(f"\n=== Telemetry Summary ===")
        print(f"E2E latency: {telemetry['e2e_latency_seconds']:.1f}s")
        print(f"Total turns: {telemetry['total_turns']}")
        print(f"Compaction events: {telemetry['compaction']['count']}")
        print(
            f"Compaction time: "
            f"{telemetry['compaction']['total_compaction_time_seconds']:.1f}s"
        )
        print(f"Peak prompt tokens: {telemetry['tokens']['peak_prompt_tokens']}")
        print(
            f"Cumulative prompt tokens: "
            f"{telemetry['tokens']['cumulative_prompt_tokens']}"
        )
        print(f"Telemetry written to: {output_path}")
        return telemetry
