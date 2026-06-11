# SPDX-License-Identifier: Apache-2.0
"""
轻量级缓存决策引擎 - Single-Rel 场景（Belady + Segment）
极简实现，快速迭代

设计目标：
1. 最小化代码修改
2. 复用现有 Belady 逻辑
3. 可快速验证 chunk 粒度收益计算
"""

# Standard
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import time

# First Party
from lmcache.logging import init_logger
from lmcache.utils import CacheEngineKey

logger = init_logger(__name__)


@dataclass
class ChunkDecisionMetrics:
    """Chunk 决策指标（精简版）"""
    chunk_hash: str
    tokens: int
    size_bytes: int
    
    # 时间成本（毫秒）
    io_time: float = 0.0        # I_c
    prefill_unit: float = 0.0   # PrefillUnit (ms/token)
    
    # 收益
    delta_use: float = 0.0      # Δ_use = t * PU * (1 - r)
    future_hits: int = 0        # N_future (Segment估计)
    current_benefit: float = 0.0
    future_benefit: float = 0.0
    total_benefit: float = 0.0  # B_c
    
    # 密度
    density: float = 0.0        # ρ_c = (B_c - φ*I_c) / s(c)
    
    # 决策
    should_load: bool = False
    bypass_reason: str = ""
    
    def __repr__(self):
        return (
            f"Chunk({self.chunk_hash[:8]}..., "
            f"tokens={self.tokens}, "
            f"benefit={self.total_benefit:.2f}, "
            f"density={self.density:.6f}, "
            f"future_hits={self.future_hits}, "
            f"load={self.should_load})"
        )


@dataclass
class AdmissionDecision:
    """准入决策结果"""
    load_chunks: List[str] = field(default_factory=list)
    recomp_chunks: List[str] = field(default_factory=list)
    evict_chunks: List[CacheEngineKey] = field(default_factory=list)
    
    # 详细指标
    chunk_metrics: Dict[str, ChunkDecisionMetrics] = field(default_factory=dict)
    
    def __repr__(self):
        return (
            f"AdmissionDecision("
            f"load={len(self.load_chunks)}, "
            f"recomp={len(self.recomp_chunks)}, "
            f"evict={len(self.evict_chunks)})"
        )


class SegmentEstimator:
    """Segment-based 未来估计器（Single-Rel场景）
    
    核心思想：
    - 根据访问轨迹预测 chunk 从载入到被驱逐的段内使用次数
    - 段边界由 Belady 驱逐决定
    """
    
    def __init__(self):
        # chunk_hash -> [使用位置列表]
        self.access_trace: Dict[str, List[int]] = {}
        # chunk_hash -> 当前ref位置
        self.current_ref: Dict[str, int] = {}
        
        logger.info("Initialized SegmentEstimator for Single-Rel scenario")
    
    def set_access_trace(self, trace: Dict[str, List[int]]):
        """设置访问轨迹（从外部预先分析）
        
        trace format: {chunk_hash: [seq_idx1, seq_idx2, ...]}
        """
        self.access_trace = trace
        self.current_ref = {k: 0 for k in trace}
        logger.info(f"Set access trace for {len(trace)} chunks")
    
    def estimate_remaining_hits(self, chunk_hash: str) -> int:
        """估计从当前位置到被驱逐前的使用次数
        
        简化版本：当前段内剩余使用次数
        TODO: 可以用更复杂的段划分逻辑（基于 Belady 驱逐预测）
        """
        if chunk_hash not in self.access_trace:
            return 0
        
        positions = self.access_trace[chunk_hash]
        current_idx = self.current_ref.get(chunk_hash, 0)
        
        if current_idx >= len(positions):
            return 0
        
        # 简化：从当前到结束的所有使用
        # 更精确的实现应该预测下次被驱逐的位置
        remaining = len(positions) - current_idx - 1  # -1 因为当前访问已完成
        return max(0, remaining)
    
    def on_access(self, chunk_hash: str):
        """记录一次访问，更新ref位置"""
        if chunk_hash in self.current_ref:
            self.current_ref[chunk_hash] += 1
    
    def reset(self):
        """重置ref计数器"""
        self.current_ref = {k: 0 for k in self.access_trace}


class CacheDecisionEngine:
    """轻量级决策引擎（Single-Rel 场景优先）
    
    核心流程：
    1. 计算每个 chunk 的收益和密度
    2. 按密度排序
    3. 依次尝试准入，必要时驱逐
    4. 交换可行性保护
    """
    
    def __init__(
        self,
        phi: float = 1.0,             # E2E模式（IO惩罚）
        w_future: float = 1.0,        # Single-Rel用1.0
        recompute_ratio: float = 0.15,
        estimator: Optional[SegmentEstimator] = None,
        enable_swap_protection: bool = True,
        default_prefill_unit: float = 0.0001,
        default_io_time: float = 5.0,
    ):
        self.phi = phi
        self.w_future = w_future
        self.recompute_ratio = recompute_ratio
        self.estimator = estimator or SegmentEstimator()
        self.enable_swap_protection = enable_swap_protection
        
        # 在线计时统计（简化版，使用默认值）
        self.avg_prefill_unit = default_prefill_unit  # ms/token
        self.avg_io_time = default_io_time           # ms per chunk
        
        logger.info(
            f"Initialized CacheDecisionEngine: "
            f"phi={phi}, w_future={w_future}, "
            f"recomp_ratio={recompute_ratio}, "
            f"swap_protection={enable_swap_protection}"
        )
    
    def update_timing_stats(
        self,
        prefill_unit: Optional[float] = None,
        io_time: Optional[float] = None,
    ):
        """更新在线计时统计（EMA平滑）"""
        alpha = 0.1  # EMA系数
        
        if prefill_unit is not None:
            self.avg_prefill_unit = (
                alpha * prefill_unit + (1 - alpha) * self.avg_prefill_unit
            )
        
        if io_time is not None:
            self.avg_io_time = (
                alpha * io_time + (1 - alpha) * self.avg_io_time
            )
    
    def calculate_chunk_benefit(
        self,
        chunk_hash: str,
        num_tokens: int,
        size_bytes: int,
        hit_times: int
    ) -> ChunkDecisionMetrics:
        """计算单个chunk的收益指标
        
        公式：
        1. Δ_use = t * (PrefillUnit - r * RecomputeUnit)
        2. B_c = (本批使用 + w_future * N_future) * Δ_use
        3. ρ_c = (B_c - φ * I_c) / s(c)
        """
        metrics = ChunkDecisionMetrics(
            chunk_hash=chunk_hash,
            tokens=num_tokens,
            size_bytes=size_bytes,
        )
        
        # 1. 估计未来使用次数
        metrics.future_hits = self.estimator.estimate_remaining_hits(chunk_hash)
        
        # 2. 计算 Δ_use（单次命中节省的时间）
        # prefill 和 recompute 都是 prefill 计算，只是 recompute 只计算部分 token
        # Δ_use = t * prefill_unit * (1 - recompute_ratio)
        metrics.prefill_unit = self.avg_prefill_unit
        metrics.delta_use = num_tokens * metrics.prefill_unit * (1.0 - self.recompute_ratio)
        
        # 3. 计算总收益 B_c
        # 本批使用1次（假设每个chunk在当前批只用1次）
        metrics.current_benefit = 1.0 * metrics.delta_use
        metrics.future_benefit = self.w_future * metrics.future_hits * metrics.delta_use
        metrics.total_benefit = metrics.current_benefit + metrics.future_benefit
        
        # 4. IO成本
        metrics.io_time = self.avg_io_time
        
        # 5. 旁路判定：B_c <= φ * I_c
        if metrics.total_benefit <= self.phi * metrics.io_time:
            metrics.should_load = False
            metrics.bypass_reason = (
                f"Low benefit: {metrics.total_benefit:.2f} <= "
                f"{self.phi * metrics.io_time:.2f}"
            )
            metrics.density = -1.0  # 标记为旁路
            return metrics
        
        # 6. 计算密度（用于排序）
        net_benefit = metrics.total_benefit - self.phi * metrics.io_time
        metrics.density = net_benefit / size_bytes
        metrics.should_load = True
        
        return metrics
    
    def should_swap(
        self,
        new_chunk_metrics: ChunkDecisionMetrics,
        victim_metrics: List[Dict],
    ) -> bool:
        """交换可行性检查
        
        只有当新chunk的净收益 > 被驱逐chunk的剩余收益时，才执行交换
        
        Args:
            new_chunk_metrics: 新chunk的指标
            victim_metrics: 被驱逐chunk的指标列表
                格式: [{'key': CacheEngineKey, 'remaining_benefit': float}, ...]
        
        Returns:
            True if swap is beneficial
        """
        if not self.enable_swap_protection:
            return True
        
        # 新chunk的净收益
        new_net_benefit = (
            new_chunk_metrics.total_benefit - 
            self.phi * new_chunk_metrics.io_time
        )
        
        # 被驱逐chunk的剩余收益总和
        victim_remaining = sum(v.get('remaining_benefit', 0.0) for v in victim_metrics)
        
        should_swap = new_net_benefit > victim_remaining
        
        if not should_swap:
            logger.debug(
                f"Swap rejected: new_benefit={new_net_benefit:.2f} <= "
                f"victim_benefit={victim_remaining:.2f}"
            )
        
        return should_swap
    
    def make_admission_decision(
        self,
        candidate_chunks: List[Dict[str, any]],
        available_capacity: int,
        current_cached_keys: List[CacheEngineKey],
        eviction_strategy,  # NaiveBeladyEvictionStrategy
    ) -> AdmissionDecision:
        """核心决策逻辑
        
        Args:
            candidate_chunks: 候选chunk列表
                格式: [{'hash': str, 'tokens': int, 'size': int}, ...]
            available_capacity: 可用容量(bytes)
            current_cached_keys: 当前缓存的keys
            eviction_strategy: 驱逐策略实例
        
        Returns:
            AdmissionDecision
        """
        decision = AdmissionDecision()
        
        # Step 1: 计算每个候选chunk的收益
        logger.debug(f"Evaluating {len(candidate_chunks)} candidate chunks")
        
        for chunk_info in candidate_chunks:
            chunk_hash = chunk_info['hash']
            metrics = self.calculate_chunk_benefit(
                chunk_hash=chunk_hash,
                num_tokens=chunk_info['tokens'],
                size_bytes=chunk_info['size'],
            )
            
            decision.chunk_metrics[chunk_hash] = metrics
            
            # 旁路判定
            if not metrics.should_load:
                decision.recomp_chunks.append(chunk_hash)
                logger.debug(f"Bypassed: {metrics}")
                continue
        
        # Step 2: 按密度降序排序
        sorted_candidates = sorted(
            [c for c in candidate_chunks if decision.chunk_metrics[c['hash']].should_load],
            key=lambda c: decision.chunk_metrics[c['hash']].density,
            reverse=True
        )
        
        logger.debug(
            f"Sorted {len(sorted_candidates)} candidates by density, "
            f"top density: {decision.chunk_metrics[sorted_candidates[0]['hash']].density:.6f if sorted_candidates else 'N/A'}"
        )
        
        # Step 3: 依次尝试准入
        capacity_left = available_capacity
        
        for chunk_info in sorted_candidates:
            chunk_hash = chunk_info['hash']
            chunk_size = chunk_info['size']
            metrics = decision.chunk_metrics[chunk_hash]
            
            if capacity_left >= chunk_size:
                # 有空间，直接准入
                decision.load_chunks.append(chunk_hash)
                capacity_left -= chunk_size
                logger.debug(f"Admitted: {metrics}, capacity_left={capacity_left}")
            else:
                # 需要驱逐
                required_space = chunk_size - capacity_left
                
                # 调用驱逐策略选择victims
                # 注意：这里需要传入fake的cache_entries给eviction_strategy
                # 简化实现：跳过交换保护检查，直接标记为recomp
                # TODO: 完整实现需要与eviction_strategy深度集成
                
                logger.debug(
                    f"Insufficient capacity for {chunk_hash[:8]}..., "
                    f"need {required_space} bytes, available {capacity_left}"
                )
                
                # 简化：不驱逐，直接recomp
                decision.recomp_chunks.append(chunk_hash)
        
        logger.info(
            f"Admission decision: {decision}, "
            f"final_capacity={capacity_left}"
        )
        
        return decision
    
    def __repr__(self):
        return (
            f"CacheDecisionEngine("
            f"phi={self.phi}, "
            f"w_future={self.w_future}, "
            f"recomp={self.recompute_ratio:.2f})"
        )
