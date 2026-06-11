# SPDX-License-Identifier: Apache-2.0
"""
GPU Cache Eviction Strategies

This module contains various eviction strategies for GPU cache management.
"""

import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from typing import Dict, List, Tuple

# First Party
from lmcache.utils import CacheEngineKey

# Forward declaration for type hints
class GPUCacheEntry:
    """Placeholder for GPUCacheEntry type"""
    pass


class GPUEvictionStrategy(ABC):
    @abstractmethod
    def select_victims(
        self, 
        cache_entries: Dict[CacheEngineKey, "GPUCacheEntry"],
        required_size: int
    ) -> Tuple[List[CacheEngineKey], int]:
        """选择要驱逐的victim，返回(keys, freed_size)"""
        pass
    
    @abstractmethod
    def on_cache_read(self, entry: "GPUCacheEntry") -> None:
        """缓存读取时调用，用于更新访问元数据（如LRU的access_time）"""
        pass
    
    @abstractmethod
    def on_cache_write(self, entry: "GPUCacheEntry") -> None:
        """缓存写入时调用，用于记录新条目"""
        pass
    
    def on_cache_remove(self, key: CacheEngineKey) -> None:
        """缓存移除时调用，用于清理策略内部状态"""
        pass


class LRUEvictionStrategy(GPUEvictionStrategy):
    def __init__(self):
        self.access_order: OrderedDict[CacheEngineKey, float] = OrderedDict()
    
    def select_victims(
        self, 
        cache_entries: Dict[CacheEngineKey, "GPUCacheEntry"],
        required_size: int
    ) -> Tuple[List[CacheEngineKey], int]:
        victims = []
        freed_size = 0
        for key in self.access_order:
            if key not in cache_entries:
                continue
            entry = cache_entries[key]
            victims.append(key)
            self.access_order.pop(key, None)
            freed_size += entry.size
            if freed_size >= required_size:
                break
        return victims, freed_size
    
    def on_cache_read(self, entry: "GPUCacheEntry") -> None:
        entry.access_time = time.perf_counter()
        entry.access_count += 1
        self.access_order.pop(entry.key, None)
        self.access_order[entry.key] = entry.access_time
    
    def on_cache_write(self, entry: "GPUCacheEntry") -> None:
        self.access_order.pop(entry.key, None)
        self.access_order[entry.key] = entry.access_time
    
    def on_cache_remove(self, key: CacheEngineKey) -> None:
        self.access_order.pop(key, None)


class FIFOEvictionStrategy(GPUEvictionStrategy):
    def select_victims(
        self, 
        cache_entries: Dict[CacheEngineKey, "GPUCacheEntry"],
        required_size: int
    ) -> Tuple[List[CacheEngineKey], int]:
        candidates = [(key, entry) for key, entry in cache_entries.items()]
        candidates.sort(key=lambda x: x[1].creation_time)
        victims = []
        freed_size = 0
        for key, entry in candidates:
            victims.append(key)
            freed_size += entry.size
            if freed_size >= required_size:
                break
        return victims, freed_size
    
    def on_cache_read(self, entry: "GPUCacheEntry") -> None:
        pass
    
    def on_cache_write(self, entry: "GPUCacheEntry") -> None:
        pass


class RandomEvictionStrategy(GPUEvictionStrategy):
    def select_victims(
        self,
        cache_entries: Dict[CacheEngineKey, "GPUCacheEntry"],
        required_size: int,
    ) -> Tuple[List[CacheEngineKey], int]:
        import random
        victims = []
        freed_size = 0
        keys = list(cache_entries.keys())
        random.shuffle(keys)
        for key in keys:
            entry = cache_entries[key]
            victims.append(key)
            freed_size += entry.size
            if freed_size >= required_size:
                break
        return victims, freed_size
    
    def on_cache_read(self, entry: "GPUCacheEntry") -> None:
        pass
    
    def on_cache_write(self, entry: "GPUCacheEntry") -> None:
        pass


class NaiveBeladyEvictionStrategy(GPUEvictionStrategy):
    def __init__(self):
        self.all_positions: Dict[int, List[int]] = {}
        # 决策引擎，由 LocalGPUBackend 注入
        self.decision_engine = None

    def set_positions(self, hashed_prompts: List[List[int]]) -> None:
        self.all_positions = {}
        for idx, prompt_chunks in enumerate(hashed_prompts):
            for prompt_chunk in prompt_chunks:
                self.all_positions.setdefault(prompt_chunk, []).append(idx)
    
    def set_decision_engine(self, engine):
        """设置决策引擎"""
        self.decision_engine = engine
    
    def _next_use_position(self, key: CacheEngineKey) -> float:
        key_str = key.chunk_hash
        if key_str not in self.all_positions:
            return float("inf")
        
        pos = getattr(key, 'ref_cnt', 0)
        positions = self.all_positions[key_str]    
        nxt_pos = pos + 1

        while nxt_pos < len(positions) and positions[nxt_pos] == positions[pos]:
            nxt_pos += 1
        if nxt_pos >= len(positions):
            return float("inf")
        return positions[nxt_pos]
    
    def _get_remaining_benefit(self, key: CacheEngineKey, entry: "GPUCacheEntry") -> float:
        """获取剩余收益（如果有决策引擎）"""
        if self.decision_engine is None:
            return 0.0
        
        # 估计未来使用次数
        future_hits = self.decision_engine.estimator.estimate_remaining_hits(
            key.chunk_hash
        )
        
        # 计算收益
        num_tokens = entry.memory_obj.get_num_tokens() if hasattr(entry.memory_obj, 'get_num_tokens') else 256
        delta_use = num_tokens * self.decision_engine.avg_prefill_unit * (1.0 - self.decision_engine.recompute_ratio)
        return future_hits * delta_use * self.decision_engine.w_future
    
    def select_victims(
        self,
        cache_entries: Dict[CacheEngineKey, "GPUCacheEntry"],
        required_size: int,
    ) -> Tuple[List[CacheEngineKey], int]:
        candidates = []
        for key, entry in cache_entries.items():
            next_pos = self._next_use_position(key)
            # 如果有决策引擎，优先驱逐收益低的
            remaining_benefit = self._get_remaining_benefit(key, entry)
            # 排序指标：下次使用最远 + 收益最低
            score = (next_pos, -remaining_benefit)  # 负号使收益低的优先
            candidates.append((score, key, entry.size, remaining_benefit))
        
        candidates.sort(key=lambda x: x[0], reverse=True)
        victims = []
        victim_metrics = []
        freed_size = 0
        for _, key, size, benefit in candidates:
            victims.append(key)
            victim_metrics.append({'key': key, 'remaining_benefit': benefit})
            freed_size += size
            if freed_size >= required_size:
                break
        return victims, freed_size
    
    def on_cache_read(self, entry: "GPUCacheEntry") -> None:
        pass
    
    def on_cache_write(self, entry: "GPUCacheEntry") -> None:
        pass
