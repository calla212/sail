# SPDX-License-Identifier: Apache-2.0
"""Lightweight per-request instrumentation for recomputation policies.

Tracks scheduler-visible workload metrics:
  - selected recompute token count (initial)
  - per-layer active recompute token count
  - per-chunk active recompute token count (CacheCraft-lite / FusionRAG-QG)
  - early stop layer per chunk (CacheCraft-lite only)

This instrumentation is intentionally cheap:
  - Python-level counters only, no GPU sync
  - Written once per check-layer call
  - Logged at request completion
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from lmcache.logging import init_logger

logger = init_logger(__name__)


@dataclass
class RecomputeInstrumentation:
    """Per-request instrumentation accumulator.

    Create one instance per request (or per batch element) and pass it
    through the policy's ``select_recompute_tokens`` / ``update_after_layer``
    calls.  Call ``log_summary()`` at the end of the request.
    """

    policy_name: str = "unknown"

    # Total tokens in all retrieved chunks (before selection).
    total_chunk_tokens: int = 0

    # Number of tokens selected at the initial check layer.
    initial_selected_count: int = 0

    # layer_id → number of active recompute tokens at that layer.
    per_layer_active_count: Dict[int, int] = field(default_factory=dict)

    # layer_id → {chunk_idx: active_token_count}
    per_layer_per_chunk_active: Dict[int, Dict[int, int]] = field(
        default_factory=dict
    )

    # chunk_idx → layer_id at which early-stop was triggered (None = never).
    # Only meaningful for CacheCraft-lite.
    early_stop_layer: Dict[int, Optional[int]] = field(default_factory=dict)

    # ── recording helpers ─────────────────────────────────────────────

    def record_initial_selection(
        self,
        total_tokens: int,
        selected_count: int,
    ) -> None:
        self.total_chunk_tokens = total_tokens
        self.initial_selected_count = selected_count

    def record_layer_active(
        self,
        layer_id: int,
        active_count: int,
        per_chunk: Optional[Dict[int, int]] = None,
    ) -> None:
        self.per_layer_active_count[layer_id] = active_count
        if per_chunk is not None:
            self.per_layer_per_chunk_active[layer_id] = per_chunk

    def record_early_stop(self, chunk_idx: int, layer_id: int) -> None:
        self.early_stop_layer[chunk_idx] = layer_id

    # ── reporting ─────────────────────────────────────────────────────

    def log_summary(self) -> None:
        """Emit a single INFO-level log line summarising this request."""
        layers_sorted = sorted(self.per_layer_active_count.keys())
        active_str = ", ".join(
            f"L{lid}={self.per_layer_active_count[lid]}" for lid in layers_sorted
        )
        early_str = ""
        if self.early_stop_layer:
            parts = [
                f"chunk{ci}@L{lid}"
                for ci, lid in sorted(self.early_stop_layer.items())
                if lid is not None
            ]
            if parts:
                early_str = f" | early_stop=[{', '.join(parts)}]"

        logger.info(
            f"[RecompInstr] policy={self.policy_name} "
            f"total={self.total_chunk_tokens} "
            f"initial_selected={self.initial_selected_count} "
            f"active=[{active_str}]{early_str}"
        )

    def to_dict(self) -> dict:
        """Return a JSON-safe summary dict."""
        return {
            "policy_name": self.policy_name,
            "total_chunk_tokens": self.total_chunk_tokens,
            "initial_selected_count": self.initial_selected_count,
            "per_layer_active_count": dict(self.per_layer_active_count),
            "per_layer_per_chunk_active": {
                k: dict(v) for k, v in self.per_layer_per_chunk_active.items()
            },
            "early_stop_layer": dict(self.early_stop_layer),
        }
