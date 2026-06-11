# SPDX-License-Identifier: Apache-2.0
"""
CraftCachePolicy – fr-score-based eviction for Cache-Craft baseline.

Extends ``BaseCachePolicy`` from LMCache.  Eviction candidates are chosen
by *lowest* accumulated ``fr_score`` (frequency-reuse score), tie-broken by
access recency (FIFO among equal-fr entries).

The ``fr_score`` for each key is updated externally via
``craft_update_fr(key, cfo)`` which adds ``1 / (ε + CFO)`` to the score.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from typing import Any, Dict

from lmcache.utils import CacheEngineKey
from lmcache.v1.storage_backend.cache_policy.base_policy import BaseCachePolicy

logger = logging.getLogger(__name__)

_EPS: float = 1e-6


class CraftPolicy(BaseCachePolicy[OrderedDict[CacheEngineKey, Any]]):
    """fr-score-based eviction policy for Cache-Craft.

    Internally keeps an ``OrderedDict`` as the mutable-mapping (same as
    LRU) so insertion order is preserved as a tie-breaker.  A parallel
    ``_fr_scores`` dict accumulates the fr value for each key.
    """

    def __init__(self) -> None:
        logger.info("Initializing CraftPolicy (fr-score eviction)")
        self._fr_scores: Dict[CacheEngineKey, float] = {}

    # ── BaseCachePolicy interface ─────────────────────────────────────

    def init_mutable_mapping(self) -> OrderedDict[CacheEngineKey, Any]:
        return OrderedDict()

    def update_on_hit(
        self,
        key: CacheEngineKey,
        cache_dict: OrderedDict[CacheEngineKey, Any],
    ) -> None:
        # Move to end so that, among equal-fr entries, recently-used
        # entries are evicted last.
        cache_dict.move_to_end(key)

    def update_on_put(
        self,
        key: CacheEngineKey,
    ) -> None:
        # Initialise fr to 0 for new keys
        if key not in self._fr_scores:
            self._fr_scores[key] = 0.0

    def update_on_force_evict(
        self,
        key: CacheEngineKey,
    ) -> None:
        self._fr_scores.pop(key, None)

    def get_evict_candidates(
        self,
        cache_dict: OrderedDict[CacheEngineKey, Any],
        num_candidates: int = 1,
    ) -> list[CacheEngineKey]:
        """Return up to *num_candidates* keys with the lowest fr_score.

        Among keys with equal fr_score, the one inserted earliest (FIFO)
        is preferred – guaranteed by iterating the OrderedDict from front.
        Only keys whose ``MemoryObj.can_evict`` is ``True`` are eligible.
        """
        # Build a list of (fr_score, insertion_order, key) for sortable
        # comparison.  We iterate the OrderedDict in insertion order, so
        # the implicit tiebreaker is FIFO.
        eligible: list[tuple[float, int, CacheEngineKey]] = []
        for idx, (key, cache) in enumerate(cache_dict.items()):
            if not cache.can_evict:
                continue
            fr = self._fr_scores.get(key, 0.0)
            eligible.append((fr, idx, key))

        # Sort by fr ascending, then by insertion order ascending (FIFO)
        eligible.sort(key=lambda t: (t[0], t[1]))

        return [key for _, _, key in eligible[:num_candidates]]

    # ── CacheCraft-specific ───────────────────────────────────────────

    def craft_update_fr(
        self,
        key: CacheEngineKey,
        cfo: float,
    ) -> None:
        """Increment the fr score: ``fr += 1 / (ε + CFO)``."""
        self._fr_scores[key] = self._fr_scores.get(key, 0.0) + 1.0 / (_EPS + cfo)
