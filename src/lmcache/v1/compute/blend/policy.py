# SPDX-License-Identifier: Apache-2.0
"""Pluggable recomputation-token-selection policies.

Three policies share the **same** CacheBlend execution substrate –
only the token-selection logic differs:

All three return a sorted ``torch.Tensor`` of token indices to
recompute, which is fed into the shared CacheBlend sparse-prefill
executor unchanged.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Optional

import torch

from lmcache.logging import init_logger
from lmcache.v1.compute.blend.instrumentation import RecomputeInstrumentation

if TYPE_CHECKING:
    from lmcache.v1.compute.blend.metadata import LMCBlendMetadata
    from lmcache.v1.config import LMCacheEngineConfig

logger = init_logger(__name__)


# ═══════════════════════════════════════════════════════════════════════
# Abstract base
# ═══════════════════════════════════════════════════════════════════════
class TokenSelectionPolicy(ABC):
    """Abstract base class for recomputation token-selection policies.

    Subclasses MUST implement ``select_recompute_tokens``.
    Subclasses MAY override ``update_after_layer`` to implement
    layer-by-layer early-stop or progressive refinement.
    """

    # ── core selection (called at check layers) ───────────────────────

    @abstractmethod
    def select_recompute_tokens(
        self,
        k_new: torch.Tensor,
        k_old: torch.Tensor,
        layer_id: int,
        recomp_ratio: float,
        chunk_size: int,
        metadata: "LMCBlendMetadata",
    ) -> torch.Tensor:
        """Return sorted indices of tokens to recompute.

        Called **only** at check layers.  The returned indices index
        into the flattened token dimension of ``k_new`` / ``k_old``.
        """
        raise NotImplementedError

    # ── optional post-layer hook (called at every layer) ──────────────

    def update_after_layer(
        self,
        layer_id: int,
        metadata: "LMCBlendMetadata",
        k_new: Optional[torch.Tensor] = None,
        k_old: Optional[torch.Tensor] = None,
    ) -> None:
        """Optional hook called after *every* layer (check or not).

        Can be used for:
          - accumulating per-chunk scores (CacheCraft-lite)
          - triggering early-stop (CacheCraft-lite)
          - progressive refinement

        Default implementation is a no-op.
        """
        pass  # pragma: no cover

    # ── per-policy default ratio ──────────────────────────────────────

    def get_default_recomp_ratio(self) -> Optional[float]:
        """Return the policy's recommended default ratio.

        If the user/config has not set an explicit ratio, the blender
        will use this value.  ``None`` means "use config as-is".
        """
        return None

    @property
    def name(self) -> str:
        return self.__class__.__name__


# ═══════════════════════════════════════════════════════════════════════
# 1. CacheBlend  (original behaviour — exact parity)
# ═══════════════════════════════════════════════════════════════════════
class CacheBlendPolicy(TokenSelectionPolicy):
    """Original CacheBlend: global top-k by diff_k.

    This is the baseline policy.  Semantics are identical to the
    original CacheBlend implementation:
      1. Compute per-token KV deviation: diff_k = ||k_new − k_old||²
      2. Select top-⌊ratio × N⌋ tokens globally.

    No chunk awareness, no early stop, no query guidance.
    """

    def select_recompute_tokens(
        self,
        k_new: torch.Tensor,
        k_old: torch.Tensor,
        layer_id: int,
        recomp_ratio: float,
        chunk_size: int = None,
        metadata: "LMCBlendMetadata" = None,
    ) -> torch.Tensor:
        diff_k = torch.sum(
            (k_new.to(torch.float32) - k_old.to(torch.float32)) ** 2, dim=[1]
        )
        total_len = diff_k.shape[0]
        topk_num = int(total_len * recomp_ratio)
        top_indices = torch.topk(diff_k, k=topk_num).indices
        top_indices, _ = torch.sort(top_indices)

        # ── instrumentation ───────────────────────────────────────────
        # instr = getattr(metadata, "instrumentation", None)
        # if instr is not None:
        #     instr.record_initial_selection(total_len, topk_num)
        #     instr.record_layer_active(layer_id, topk_num)

        return top_indices

    def get_default_recomp_ratio(self) -> Optional[float]:
        # Keep whatever the config/repo uses — no override.
        return None


# ═══════════════════════════════════════════════════════════════════════
# 2. Cache-Craft-lite
# ═══════════════════════════════════════════════════════════════════════
class CacheCraftLitePolicy(TokenSelectionPolicy):
    DEFAULT_RATIO = 0.30

    def __init__(
        self,
        focus_top_m: int = 2,
        focus_stable_window: int = 3,
        early_stop_start_frac: float = 0.35,
        unfocused_reduction: float = 0.0,
    ):
        """
        Args:
            focus_top_m: Number of top chunks considered "focused".
            focus_stable_window: Consecutive layers the focused set must
                remain unchanged before early-stop triggers.
            early_stop_start_frac: Fraction of total layers after which
                early-stop detection begins (e.g. 0.35 → layer 11 for
                a 32-layer model).
            unfocused_reduction: After early-stop triggers, unfocused
                chunk budgets are multiplied by this factor.  0.0 means
                complete stop.
        """
        self.focus_top_m = focus_top_m
        self.focus_stable_window = focus_stable_window
        self.early_stop_start_frac = early_stop_start_frac
        self.unfocused_reduction = unfocused_reduction

    def select_recompute_tokens(
        self,
        k_new: torch.Tensor,
        k_old: torch.Tensor,
        layer_id: int,
        recomp_ratio: float,
        chunk_size: int,
        metadata: "LMCBlendMetadata",
    ) -> torch.Tensor:
        N = k_new.shape[0]
        device = k_new.device
        num_chunks = max((N + chunk_size - 1) // chunk_size, 1)

        # ── 1. per-token diff_k ──────────────────────────────────────
        diff_k = torch.sum(
            (k_new.to(torch.float32) - k_old.to(torch.float32)) ** 2, dim=[1]
        )

        # ── 2. per-chunk relevance score (mean diff_k as staleness) ──
        chunk_scores = torch.zeros(num_chunks, device=device, dtype=torch.float32)
        chunk_ranges: list[tuple[int, int]] = []
        for ci in range(num_chunks):
            s = ci * chunk_size
            e = min(s + chunk_size, N)
            chunk_ranges.append((s, e))
            chunk_scores[ci] = diff_k[s:e].mean()

        # ── 3. total budget allocation across chunks ─────────────────
        # K_total = floor(rho * N)
        # N_j = round(K_total * score_j / sum(score))
        # (Paper formula with context_sensitivity = 1)
        K_total = max(int(recomp_ratio * N), 1)
        score_sum = chunk_scores.sum() + 1e-12
        chunk_budgets = torch.round(
            K_total * chunk_scores / score_sum
        ).to(torch.long)

        # ── apply early-stop mask if triggered ───────────────────────
        es_state = getattr(metadata, "_cachecraft_early_stop_state", None)
        if es_state is not None and es_state.get("triggered", False):
            unfocused_mask = es_state["unfocused_mask"]  # bool[num_chunks]
            if unfocused_mask is not None and unfocused_mask.shape[0] == num_chunks:
                for ci in range(num_chunks):
                    if unfocused_mask[ci]:
                        chunk_budgets[ci] = max(
                            int(chunk_budgets[ci].item() * self.unfocused_reduction),
                            0,
                        )

        # ensure at least 1 token total
        if chunk_budgets.sum() == 0:
            # give 1 token to the highest-scoring chunk
            best_ci = chunk_scores.argmax().item()
            chunk_budgets[best_ci] = 1

        # ── 4. per-chunk top-N_j selection ───────────────────────────
        all_indices: list[torch.Tensor] = []
        per_chunk_active: dict[int, int] = {}

        for ci in range(num_chunks):
            s, e = chunk_ranges[ci]
            chunk_len = e - s
            budget = min(int(chunk_budgets[ci].item()), chunk_len)

            if budget <= 0:
                per_chunk_active[ci] = 0
                continue

            chunk_diff = diff_k[s:e]
            if budget >= chunk_len:
                local_idx = torch.arange(chunk_len, device=device)
            else:
                local_idx = torch.topk(chunk_diff, k=budget).indices

            all_indices.append(local_idx + s)
            per_chunk_active[ci] = local_idx.shape[0]

        if len(all_indices) == 0:
            # safety: select at least one token
            all_indices.append(torch.tensor([0], device=device, dtype=torch.long))
            per_chunk_active[0] = 1

        top_indices = torch.cat(all_indices)
        top_indices, _ = torch.sort(top_indices)

        # ── 5. store chunk metadata for early-stop tracking ──────────
        metadata.chunk_focus_mask = (chunk_budgets > 0)
        metadata._cachecraft_chunk_scores_layer = {
            "layer_id": layer_id,
            "chunk_scores": chunk_scores.detach(),
        }

        # Initialise early-stop cumulative state if not present
        if not hasattr(metadata, "_cachecraft_early_stop_state") or \
                metadata._cachecraft_early_stop_state is None:
            metadata._cachecraft_early_stop_state = {
                "cumulative_scores": torch.zeros(
                    num_chunks, device=device, dtype=torch.float32
                ),
                "prev_focused_set": None,
                "stable_count": 0,
                "triggered": False,
                "unfocused_mask": None,
                "num_chunks": num_chunks,
                "chunk_size": chunk_size,
            }

        # ── 6. instrumentation ───────────────────────────────────────
        instr = getattr(metadata, "instrumentation", None)
        if instr is not None:
            instr.record_initial_selection(N, int(top_indices.shape[0]))
            instr.record_layer_active(
                layer_id, int(top_indices.shape[0]), per_chunk_active
            )

        return top_indices

    # ── layer-by-layer early-stop tracking ────────────────────────────

    def update_after_layer(
        self,
        layer_id: int,
        metadata: "LMCBlendMetadata",
        k_new: Optional[torch.Tensor] = None,
        k_old: Optional[torch.Tensor] = None,
    ) -> None:
        """Accumulate per-chunk scores and check early-stop condition.

        This is called **after every layer** by the blender.  It:
          1. Accumulates chunk-level scores (from diff_k if available,
             or from stored check-layer scores).
          2. After ``early_stop_start_frac`` of total layers, starts
             watching whether the top-m focused chunk set is stable.
          3. If the focused set stays unchanged for
             ``focus_stable_window`` consecutive layers, marks all other
             chunks as unfocused.

        The early-stop mask is consumed at the **next** check layer's
        ``select_recompute_tokens`` call, where unfocused chunks get
        reduced/zero budget.

        Faithful to paper
        -----------------
        The chunk-level early-stop idea is preserved: some chunks stop
        recomputing after enough layers.  The stable-top-m detector
        is a practical simplification of the paper's exact focused-
        chunk criterion.
        """
        es_state = getattr(metadata, "_cachecraft_early_stop_state", None)
        if es_state is None or es_state.get("triggered", False):
            return

        num_chunks = es_state["num_chunks"]
        chunk_size = es_state["chunk_size"]
        cumulative = es_state["cumulative_scores"]

        # ── add this layer's contribution ─────────────────────────────
        # Use stored check-layer scores if available; otherwise
        # accumulate from diff_k if the tensors are provided.
        layer_info = getattr(metadata, "_cachecraft_chunk_scores_layer", None)
        if layer_info is not None and layer_info["layer_id"] == layer_id:
            cumulative += layer_info["chunk_scores"]
        elif k_new is not None and k_old is not None:
            # Compute chunk mean diff at non-check layers too (cheap).
            N = min(k_new.shape[0], k_old.shape[0])
            diff_k = torch.sum(
                (k_new[:N].to(torch.float32) - k_old[:N].to(torch.float32)) ** 2,
                dim=[1],
            )
            for ci in range(num_chunks):
                s = ci * chunk_size
                e = min(s + chunk_size, N)
                if e > s:
                    cumulative[ci] += diff_k[s:e].mean()
        else:
            # No data to accumulate — keep previous scores.
            return

        es_state["cumulative_scores"] = cumulative

        # ── determine total layers for threshold ──────────────────────
        # We only start checking once layer_id exceeds the start
        # fraction threshold.  For robustness, use a minimum of 8.
        _min_layer = max(8, int(layer_id * self.early_stop_start_frac))
        if layer_id < _min_layer:
            return

        # ── top-m focused set ─────────────────────────────────────────
        m = min(self.focus_top_m, num_chunks)
        focused_set = set(
            torch.topk(cumulative, k=m).indices.cpu().tolist()
        )

        prev_set = es_state["prev_focused_set"]
        if prev_set is not None and focused_set == prev_set:
            es_state["stable_count"] += 1
        else:
            es_state["stable_count"] = 1
        es_state["prev_focused_set"] = focused_set

        # ── trigger early stop ────────────────────────────────────────
        if es_state["stable_count"] >= self.focus_stable_window:
            unfocused = torch.ones(num_chunks, dtype=torch.bool)
            for ci in focused_set:
                unfocused[ci] = False
            es_state["unfocused_mask"] = unfocused
            es_state["triggered"] = True

            # ── instrumentation: record early-stop layer per chunk ────
            instr = getattr(metadata, "instrumentation", None)
            if instr is not None:
                for ci in range(num_chunks):
                    if unfocused[ci]:
                        instr.record_early_stop(ci, layer_id)

            logger.debug(
                f"[CacheCraft-lite] Early stop triggered at layer {layer_id}; "
                f"focused chunks = {sorted(focused_set)}"
            )

    def get_default_recomp_ratio(self) -> Optional[float]:
        return self.DEFAULT_RATIO


# ═══════════════════════════════════════════════════════════════════════
# 3. FusionRAG-QG  (online Query-Guided selection)
# ═══════════════════════════════════════════════════════════════════════
class FusionRAGQGPolicy(TokenSelectionPolicy):
    """FusionRAG-QG: query-guided critical-token selection.

    Preserved from paper
    --------------------
    * **Online question-guided relevance scoring**: each cached token
      is scored by its similarity to the "question" (query)
      representation, making selection content-driven rather than
      position-biased.
    * **Combined scoring**: ``(1-α)·diff_k_norm + α·relevance_norm``
      blends KV staleness with query relevance.
    * Sparse recomputation through the existing CacheBlend executor.

    Intentionally NOT implemented
    -----------------------------
    * Similarity-Guided offline preprocessing.
    * Alternative-Path mechanism.
    * Asynchronous KV cache scheduler.
    * Custom Q-Sparse-Attn kernel.
    * Exclusive page management / special batch decode path.

    These are irrelevant to the scheduler-visible recomputation
    workload that our paper compares.

    How query context is supplied
    -----------------------------
    Before calling ``blend()`` / ``batch_blend()``, the caller invokes
    ``blender.set_query_context(query_token_ids)`` which stores query
    hidden states in ``metadata.query_hidden_states``.  At each check
    layer, the policy projects those hidden states through the layer's
    QKV projection to obtain approximate query-K vectors.

    Approximation note
    ------------------
    We project the *embedding-level* query hidden states through each
    layer's K-projection rather than running a full forward pass for
    the query tokens.  The rotary mismatch between the projected
    query-K (no rotary) and the cached k_old (with rotary) is an
    accepted approximation — the relative ordering of token relevance
    is approximately preserved, which is sufficient for top-k selection.
    """

    # Default recompute ratio for FusionRAG-QG (paper recommendation).
    DEFAULT_RATIO = 0.15

    def __init__(
        self,
        vllm_model=None,
        alpha: float = 0.5,
    ):
        """
        Args:
            vllm_model: The vLLM model instance, needed to project
                query embeddings through per-layer K projections.
            alpha: Weight for query-guided relevance in the combined
                score.  0.0 = pure diff_k, 1.0 = pure query relevance.
        """
        self._vllm_model = vllm_model
        self.alpha = alpha

    def select_recompute_tokens(
        self,
        k_new: torch.Tensor,
        k_old: torch.Tensor,
        layer_id: int,
        recomp_ratio: float,
        chunk_size: int,
        metadata: "LMCBlendMetadata",
    ) -> torch.Tensor:
        N = k_new.shape[0]
        topk_num = max(int(N * recomp_ratio), 1)

        # ── base score: diff_k ────────────────────────────────────────
        diff_k = torch.sum(
            (k_new.to(torch.float32) - k_old.to(torch.float32)) ** 2, dim=[1]
        )

        # ── query-guided relevance ────────────────────────────────────
        query_hidden = getattr(metadata, "query_hidden_states", None)

        if (
            query_hidden is not None
            and query_hidden.shape[0] > 0
            and self._vllm_model is not None
        ):
            try:
                score = self._compute_combined_score(
                    diff_k, k_old, query_hidden, layer_id
                )
            except Exception as e:
                logger.warning(
                    f"FusionRAG-QG query scoring failed at layer "
                    f"{layer_id}: {e}. Falling back to diff_k."
                )
                score = diff_k
        else:
            # No query context or no model → pure diff_k (safe fallback).
            # This is explicitly logged so the user knows FusionRAG-QG
            # fell back.
            if query_hidden is None or (
                query_hidden is not None and query_hidden.shape[0] == 0
            ):
                logger.debug(
                    f"[FusionRAG-QG] No query context at layer {layer_id}; "
                    f"falling back to diff_k only."
                )
            score = diff_k

        top_indices = torch.topk(score, k=topk_num).indices
        top_indices, _ = torch.sort(top_indices)

        # ── per-chunk active counts for instrumentation ───────────────
        per_chunk_active: dict[int, int] = {}
        num_chunks = max((N + chunk_size - 1) // chunk_size, 1)
        for ci in range(num_chunks):
            s = ci * chunk_size
            e = min(s + chunk_size, N)
            count = int(((top_indices >= s) & (top_indices < e)).sum().item())
            if count > 0:
                per_chunk_active[ci] = count

        # ── instrumentation ───────────────────────────────────────────
        instr = getattr(metadata, "instrumentation", None)
        if instr is not None:
            instr.record_initial_selection(N, topk_num)
            instr.record_layer_active(layer_id, topk_num, per_chunk_active)

        return top_indices

    # ── helpers ───────────────────────────────────────────────────────

    def _compute_combined_score(
        self,
        diff_k: torch.Tensor,
        k_old: torch.Tensor,
        query_hidden: torch.Tensor,
        layer_id: int,
    ) -> torch.Tensor:
        """Combine diff_k with query-guided relevance.

        Algorithm (faithful to FusionRAG-QG paper idea):
          1. Project query embeddings through this layer's K-projection
             to obtain approximate query-K vectors.
          2. Compute max-similarity: max_q(k_old · query_k^T) per token.
          3. Normalise both scores to [0, 1].
          4. Return weighted sum: (1-α)·diff_k_norm + α·rel_norm.

        This is content-driven, not position-biased, faithful to the
        paper's intent.
        """
        layer_module = self._vllm_model.model.layers[layer_id]

        with torch.no_grad():
            qkv_out, _ = layer_module.self_attn.qkv_proj(query_hidden)
            _, query_k, _ = qkv_out.split(
                [
                    layer_module.self_attn.q_size,
                    layer_module.self_attn.kv_size,
                    layer_module.self_attn.kv_size,
                ],
                dim=-1,
            )

        # sim: [N, Q] = k_old @ query_k^T  →  relevance: [N]
        sim = torch.matmul(k_old.to(torch.float32), query_k.to(torch.float32).T)
        relevance = sim.max(dim=1).values  # [N]

        # normalise both scores to [0, 1]
        diff_norm = diff_k / (diff_k.max() + 1e-8)
        rel_min = relevance.min()
        rel_range = relevance.max() - rel_min + 1e-8
        rel_norm = (relevance - rel_min) / rel_range

        return (1.0 - self.alpha) * diff_norm + self.alpha * rel_norm

    def get_default_recomp_ratio(self) -> Optional[float]:
        return self.DEFAULT_RATIO


# ═══════════════════════════════════════════════════════════════════════
# Policy factory
# ═══════════════════════════════════════════════════════════════════════
def create_policy(
    config: "LMCacheEngineConfig",
    vllm_model=None,
) -> TokenSelectionPolicy:
    """Instantiate a ``TokenSelectionPolicy`` from configuration.

    Selection priority (first match wins):
      1. ``extra_config["recompute_policy"]``
      2. Environment variable ``RECOMP_POLICY``
      3. Fallback → ``"cacheblend"``

    Valid policy names (case-insensitive):
      * ``cacheblend``
      * ``cachecraft_lite`` (or ``cachecraft``)
      * ``fusionrag_qg`` (or ``fusionrag``)
    """
    import os

    extra = config.extra_config or {}

    # ── determine policy name ─────────────────────────────────────────
    policy_name = (
        extra.get("recompute_policy")
        or os.environ.get("RECOMP_POLICY")
        or "cacheblend"
    ).lower().strip()

    # ── instantiate ───────────────────────────────────────────────────
    if policy_name == "cacheblend":
        logger.info("[RecompPolicy] Using CacheBlendPolicy")
        return CacheBlendPolicy()

    if policy_name in ("cachecraft_lite", "cachecraft"):
        focus_top_m = int(extra.get("cachecraft_focus_top_m", 2))
        focus_stable_window = int(extra.get("cachecraft_focus_stable_window", 3))
        early_stop_start_frac = float(
            extra.get("cachecraft_early_stop_start_frac", 0.35)
        )
        unfocused_reduction = float(
            extra.get("cachecraft_unfocused_reduction", 0.0)
        )
        logger.info(
            f"[RecompPolicy] Using CacheCraftLitePolicy ("
            f"focus_top_m={focus_top_m}, "
            f"focus_stable_window={focus_stable_window}, "
            f"early_stop_start_frac={early_stop_start_frac}, "
            f"unfocused_reduction={unfocused_reduction})"
        )
        return CacheCraftLitePolicy(
            focus_top_m=focus_top_m,
            focus_stable_window=focus_stable_window,
            early_stop_start_frac=early_stop_start_frac,
            unfocused_reduction=unfocused_reduction,
        )

    if policy_name in ("fusionrag_qg", "fusionrag"):
        alpha = float(extra.get("fusionrag_alpha", 0.5))
        logger.info(
            f"[RecompPolicy] Using FusionRAGQGPolicy (alpha={alpha})"
        )
        return FusionRAGQGPolicy(vllm_model=vllm_model, alpha=alpha)

    logger.warning(
        f"[RecompPolicy] Unknown policy '{policy_name}'; "
        f"falling back to CacheBlendPolicy."
    )
    return CacheBlendPolicy()
