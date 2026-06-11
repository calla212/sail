# SPDX-License-Identifier: Apache-2.0
# Standard
from concurrent.futures import Future
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence
import threading
import time
import os
import json

# Third Party
import torch

# First Party
from lmcache.logging import init_logger
from lmcache.observability import LMCStatsMonitor, PrometheusLogger
from lmcache.utils import CacheEngineKey, _lmcache_nvtx_annotate
from lmcache.v1.cache_controller.message import KVAdmitMsg, KVEvictMsg
from lmcache.v1.config import LMCacheEngineConfig
from lmcache.v1.memory_management import (
    MemoryAllocatorInterface,
    MemoryFormat,
    MemoryObj,
    MixedMemoryAllocator,
    NixlCPUMemoryAllocator,
    GPUMemoryAllocator,
)
from lmcache.v1.storage_backend.abstract_backend import AllocatorBackendInterface
from lmcache.v1.storage_backend.cache_policy import get_cache_policy

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.cache_controller.worker import LMCacheWorker

logger = init_logger(__name__)

POS_GPU_CACHE = 0
POS_CPU_CACHE = 1
POS_DISK_CACHE = 2

# =======================================
from dataclasses import dataclass
from lmcache.v1.storage_backend.gpu_eviction_strategy import (
    GPUEvictionStrategy,
    LRUEvictionStrategy,
    FIFOEvictionStrategy,
    RandomEvictionStrategy,
    NaiveBeladyEvictionStrategy,
)
from lmcache.v1.storage_backend.cache_decision import (
    CacheDecisionEngine,
    SegmentEstimator,
)


@dataclass
class CacheEntry:
    """GPU缓存条目，包含元数据用于驱逐策略"""
    key: CacheEngineKey
    memory_obj: MemoryObj
    size: int  # 缓存大小（字节）
    access_time: float  # 最后访问时间
    access_count: int  # 访问次数
    creation_time: float = 0.0  # 创建时间

    def __post_init__(self):
        if self.creation_time == 0.0:
            self.creation_time = time.perf_counter()
        if self.access_time == 0.0:
            self.access_time = self.creation_time


class GPUCacheStatistics:
    """GPU缓存统计信息（整合到框架的监控系统）"""
    def __init__(self):
        self.creation_time = time.perf_counter()
        self.total_entries = 0
        self.total_size_bytes = 0
        
        # 细分命中统计
        self.gpu_hit_count = 0          # GPU cache命中
        self.cpu_hit_count = 0          # CPU cache命中
        self.disk_hit_count = 0         # Disk命中（延迟加载）
        
        # 导入统计（从其他层级加载到GPU）
        self.runtime_to_gpu_count = 0   # 运行时计算结果写入GPU
        self.cpu_to_gpu_count = 0       # CPU → GPU导入
        self.disk_to_gpu_count = 0      # Disk → GPU导入（预加载）
        
        # Miss统计
        self.gpu_miss_count = 0         # GPU cache miss（需要回退到CPU/Disk）
        self.cpu_miss_count = 0         # CPU cache miss（需要回退到Disk）
        self.total_miss_count = 0       # 完全miss（所有层级都没找到）
        
        # GPU驱逐统计
        self.eviction_count = 0
        self.written_count = 0
        self.written_size_bytes = 0
        
        self.total_access_time = 0.0
        self.max_cache_size = 0
        self._stats_output = False  # 防止重复输出

        self.output_path = "/hpc2hdd/home/hyin744/Program/prefix/logs/"
        task_name = os.getenv("LMCACHE_PC_TASK_NAME", None)
        if task_name is not None:
            self.output_path = os.path.join(self.output_path, task_name)
        os.makedirs(self.output_path, exist_ok=True)
    
    @property
    def hit_rate(self) -> float:
        total_requests = self.gpu_hit_count + self.gpu_miss_count
        return self.gpu_hit_count / total_requests if total_requests > 0 else 0.0
    
    @property
    def total_hit_count(self) -> int:
        return self.gpu_hit_count + self.cpu_hit_count + self.disk_hit_count
    
    @property
    def memory_utilization(self) -> float:
        return self.total_size_bytes / self.max_cache_size if self.max_cache_size > 0 else 0.0
    
    @property
    def average_access_time(self) -> float:
        total_accesses = self.hit_count + self.miss_count
        return self.total_access_time / total_accesses if total_accesses > 0 else 0.0
    
    @property
    def uptime_seconds(self) -> float:
        return time.perf_counter() - self.creation_time
    
    def _auto_output_stats(self, file_name) -> None:
        # 防止重复输出
        if self._stats_output:
            return
        self._stats_output = True
        
        logger.info(f"Output GPU cache stats to {self.output_path}")
        stats_dict = {
            "total_entries": self.total_entries,
            "total_size_bytes": self.total_size_bytes,
            
            # 命中统计
            "gpu_hit_count": self.gpu_hit_count,
            "cpu_hit_count": self.cpu_hit_count,
            "disk_hit_count": self.disk_hit_count,
            "total_hit_count": self.total_hit_count,
            
            # 导入统计
            "runtime_to_gpu_count": self.runtime_to_gpu_count,
            "cpu_to_gpu_count": self.cpu_to_gpu_count,
            "disk_to_gpu_count": self.disk_to_gpu_count,
            
            # Miss统计
            "gpu_miss_count": self.gpu_miss_count,
            "cpu_miss_count": self.cpu_miss_count,
            "total_miss_count": self.total_miss_count,
            
            # GPU统计
            "eviction_count": self.eviction_count,
            "written_count": self.written_count,
            "written_size_bytes": self.written_size_bytes,
            
            # 性能指标
            "gpu_hit_rate": self.hit_rate,
            "memory_utilization": self.memory_utilization,
            "average_access_time": self.average_access_time,
            "uptime_seconds": self.uptime_seconds
        }

        logger.info(f"GPU cache stats: {stats_dict}")
        try:
            file_path = os.path.join(self.output_path, file_name)
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(stats_dict, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"Failed to write GPU cache stats: {e}")


# ============================================================================
# GPU Cache Backend Configuration
# ============================================================================

class LocalGPUBackendConfig:
    """GPU缓存后端配置"""
    def __init__(self, config_path: Optional[str] = None):
        if config_path and os.path.isfile(config_path):
            try:
                import yaml
                with open(config_path, "r", encoding="utf-8") as f:
                    config = yaml.safe_load(f)
            except Exception as e:
                config = {}
        else:
            config = {}
        
        self.enable_statistics = config.get("enable_statistics", False)
        self.mem_setting_strategy = config.get("mem_setting_strategy", "fixed")
        self.mem_setting = config.get("mem_setting", 4.0)
        self.eviction_strategy = config.get("eviction_strategy", "lru")
        
        # 缓存决策引擎配置（默认开启）
        self.cache_decision_phi = config.get("cache_decision_phi", 1.0)
        self.cache_decision_w_future = config.get("cache_decision_w_future", 1.0)
        self.cache_decision_recompute_ratio = config.get("cache_decision_recompute_ratio", 0.15)
        self.cache_decision_enable_swap_protection = config.get("cache_decision_enable_swap_protection", True)
        
        # 在线计时默认值
        self.default_prefill_unit = config.get("default_prefill_unit", 0.0001)  # ms/token
        self.default_io_time = config.get("default_io_time", 5.0)  # ms per chunk
        
        logger.info(f"Use the local gpu config: {config}")

class LocalGPUBackend(AllocatorBackendInterface):
    def __init__(
        self,
        config: LMCacheEngineConfig,
        memory_allocator: MemoryAllocatorInterface,
        dst_device: str = "cuda",
        lmcache_worker: Optional["LMCacheWorker"] = None,
    ):
        super().__init__(dst_device)
        self.cpu_memory_allocator = memory_allocator
        self.lmcache_worker = lmcache_worker
        self.instance_id = config.lmcache_instance_id

        self.cpu_lock = threading.Lock()
        self.cpu_cache_policy = get_cache_policy(config.cache_policy)
        self.cpu_cache = self.cpu_cache_policy.init_mutable_mapping()
        self.cpu_available_size = config.max_local_cpu_size * (1024**3) * 0.7
        self.cpu_cache_size = config.max_local_cpu_size * (1024**3) * 0.7

        # to help maintain suffix -> prefix order in the dict
        # assumption: only one request is looked up at a time
        # (only one worker per cache engine)
        self.keys_in_request: List[CacheEngineKey] = []

        self.device = dst_device
        self.gpu_lock = threading.Lock()
        self.gpu_config = LocalGPUBackendConfig(
            getattr(config, 'gpu_cache_config_path', None)
        )
        
        total_mem = torch.cuda.get_device_properties(self.device).total_memory
        if self.gpu_config.mem_setting_strategy == "prop":
            self.gpu_cache_size = int(total_mem * self.gpu_config.mem_setting)
        else:
            self.gpu_cache_size = int(self.gpu_config.mem_setting * (1024**3))
        self.gpu_memory_allocator = GPUMemoryAllocator(self.gpu_cache_size, device=dst_device)
        self.gpu_cache_size *= 0.7 # TODO: 显存碎片
        self.gpu_available_size = self.gpu_cache_size
        
        self.gpu_cache: Dict[CacheEngineKey, CacheEntry] = {}
        
        self.disk_cache_metainfo: Dict[str, dict] = {}
        
        if self.gpu_config.enable_statistics:
            self.gpu_statistics = GPUCacheStatistics()
            self.gpu_statistics.max_cache_size = self.gpu_cache_size
        else:
            self.gpu_statistics = None
        
        assert (hasattr(config, 'prompt_dump_dir')) and (config.prompt_dump_dir is not None)
        self.prompt_cache_dir = config.prompt_dump_dir
        task_name = os.getenv("LMCACHE_PC_TASK_NAME", None)
        if task_name is not None:
            self.prompt_cache_dir = os.path.join(self.prompt_cache_dir, task_name)
        self._load_cache_index(self.prompt_cache_dir)

        self.access_info = [{}, {}, {}]  # GPU, CPU, Disk

        self._cleanup_registered = False
        self._register_cleanup()

        #############################################################       
        self.eviction_strategy = self._create_eviction_strategy(
            self.gpu_config.eviction_strategy
        )
        
        self.decision_engine = CacheDecisionEngine(
            phi=self.gpu_config.cache_decision_phi,
            w_future=self.gpu_config.cache_decision_w_future,
            recompute_ratio=self.gpu_config.cache_decision_recompute_ratio,
            estimator=SegmentEstimator(),
            enable_swap_protection=self.gpu_config.cache_decision_enable_swap_protection,
            default_prefill_unit=self.gpu_config.default_prefill_unit,
            default_io_time=self.gpu_config.default_io_time,
        )
        
        if isinstance(self.eviction_strategy, NaiveBeladyEvictionStrategy):
            self.eviction_strategy.set_decision_engine(self.decision_engine)
        logger.info(f"Enabled cache decision engine: {self.decision_engine}")
        ############################################################
        
        logger.info(
            f"Initialized LocalGPUBackend: "
            f"device={self.device}, "
            f"cache_size={self.gpu_cache_size / 1024**3:.2f}GB, "
            f"strategy={self.gpu_config.eviction_strategy}, "
            f"metainfo_entries={len(self.disk_cache_metainfo)}"
        )

    def __str__(self):
        return self.__class__.__name__
    
    def _should_load_disk(self, key: CacheEngineKey) -> bool:
        return True

        key_str = key.to_string().split("/")[-1]
        if key_str not in self.disk_cache_metainfo:
            return False
        
        meta = self.disk_cache_metainfo[key_str]
        shape = meta.get("shape")
        num_tokens = shape[1] if len(shape) > 1 else 256
        size_bytes = meta.get("nbytes", 0)
        
        if size_bytes == 0 or num_tokens == 0:
            return False
        
        metrics = self.decision_engine.calculate_chunk_benefit(
            chunk_hash=key.chunk_hash,
            num_tokens=num_tokens,
            size_bytes=size_bytes,
        )
        
        return metrics.should_load

    def contains(self, key: CacheEngineKey, pin: bool = False) -> bool:
        with self.gpu_lock:
            if key in self.gpu_cache:
                memory_obj = self.gpu_cache[key].memory_obj
                self.record_access(key, POS_GPU_CACHE)
                if pin:
                    memory_obj.pin()
                    self.keys_in_request.append(key)
                print(f"[DEBUG] contains key={key.to_string()} POS_GPU_CACHE")
                return True
        with self.cpu_lock:
            if key in self.cpu_cache:
                memory_obj = self.cpu_cache[key]
                self.record_access(key, POS_CPU_CACHE)
                if pin:
                    memory_obj.pin()
                    self.keys_in_request.append(key)
                print(f"[DEBUG] contains key={key.to_string()} POS_CPU_CACHE")
                return True
        print(f"[DEBUG] contains key={key.to_string()} FALSE")
        return False
        key_str = key.to_string().split("/")[-1]
        if key_str in self.disk_cache_metainfo:
            meta = self.disk_cache_metainfo[key_str]
            if self._should_load_disk(key): # TODO: Prefecth 可以考虑先读到CPU了?
                self.record_access(key, POS_DISK_CACHE)
                print(f"[DEBUG] contains key={key.to_string()} POS_DISK_CACHE")
                return True
        return False
    
    def touch_cache(self):
        return
        
    def exists_in_put_tasks(self, key: CacheEngineKey) -> bool:
        assert False, "MAYBE NOT USED"
        return False

    def submit_put_task(
        self, key: CacheEngineKey, memory_obj: MemoryObj
    ) -> Optional[Future]:
        """
        Synchronously put the MemoryObj into the local cpu backend.
        """
        # TODO: write to GPU / Disk cache if needed
        print(f"[DEBUG] submit_put_task key={key.to_string()}")
        with self.cpu_lock:
            if key in self.cpu_cache:
                return None

            memory_obj.ref_count_up()
            self.cpu_cache[key] = memory_obj

            self.cpu_cache_policy.update_on_put(key)

            # TODO(Jiayi): optimize this with batching?
            # push kv admit msg
            if self.lmcache_worker is not None:
                self.lmcache_worker.put_msg(
                    KVAdmitMsg(
                        self.instance_id, key.worker_id, key.chunk_hash, str(self)
                    )
                )
        return None

    def batched_submit_put_task(
        self,
        keys: Sequence[CacheEngineKey],
        memory_objs: List[MemoryObj],
        transfer_spec=None,
    ) -> None:
        # TODO(Jiayi): optimize this with batching
        for key, memory_obj in zip(keys, memory_objs, strict=False):
            self.submit_put_task(key, memory_obj)

    def get_blocking(
        self,
        key: CacheEngineKey,
    ) -> Optional[MemoryObj]:
        assert False, "MAYBE NOT USED"

    async def batched_get_non_blocking(
        self,
        lookup_id: str,
        keys: list[CacheEngineKey]
    ) -> list[MemoryObj]:
        mem_objs = []
        for key in keys:
            memory_obj = None
            if key in self.gpu_cache:
                with self.gpu_lock:
                    memory_obj = self.gpu_cache[key].memory_obj
                    memory_obj.ref_count_up()
            elif key in self.cpu_cache:
                with self.cpu_lock:
                    memory_obj = self.cpu_cache[key]
                    memory_obj.ref_count_up()
            assert memory_obj is not None, f"Failed to get memory_obj for key {key.to_string()} ==> {key in self.cpu_cache} {key in self.gpu_cache}"
            mem_objs.append(memory_obj)
        return mem_objs

    async def batched_async_contains(
        self,
        lookup_id: str,
        keys: List[CacheEngineKey],
        pin: bool = False,
    ) -> int:
        assert False, "MAYBE NOT USED"

    def pin(self, key: CacheEngineKey) -> bool:
        assert False, "MAYBE NOT USED"

    def unpin(self, key: CacheEngineKey) -> bool:
        if key in self.gpu_cache:
            with self.gpu_lock:
                memory_obj = self.gpu_cache[key].memory_obj
                memory_obj.unpin()
                return True
        if key in self.cpu_cache:
            with self.cpu_lock:
                memory_obj = self.cpu_cache[key]
                memory_obj.unpin()
                return True
        return False

    def remove(self, key: CacheEngineKey, force: bool = True) -> bool:
        assert False, "MAYBE NOT USED"

    @_lmcache_nvtx_annotate
    def allocate(
        self,
        shape: torch.Size,
        dtype: torch.dtype,
        fmt: Optional[MemoryFormat] = None,
        eviction: bool = True,
        busy_loop: bool = True,
    ) -> Optional[MemoryObj]:
        assert False, "MAYBE NOT USED"

    @_lmcache_nvtx_annotate
    def batched_allocate(
        self,
        shape: torch.Size,
        dtype: torch.dtype,
        batch_size: int,
        fmt: Optional[MemoryFormat] = None,
        eviction: bool = True,
        busy_loop: bool = True,
    ) -> Optional[List[MemoryObj]]:
        """
        Batched allocate `batch_size` memory objects of shape and dtype
        evict if necessary. Storage manager should always call
        local_cpu_backend.allocate() to get memory objects
        regardless of whether local_cpu is True or False
        """
        if fmt is None:
            fmt = MemoryFormat.KV_2TD

        memory_objs = self.cpu_memory_allocator.batched_allocate(
            shape, dtype, batch_size, fmt
        )

        if memory_objs is not None or not eviction:
            return memory_objs

        assert isinstance(self.cpu_memory_allocator, MixedMemoryAllocator) or isinstance(
            self.cpu_memory_allocator, NixlCPUMemoryAllocator
        )

        evict_keys_count = 0
        num_attempts = 0
        while True:
            wait_other_requests = True
            # TODO(Jiayi): optimize `num_candidates` with estimation.
            # Accurate estimation is hard due to fragmentation
            num_candidates = 1
            evict_keys = None
            with self.cpu_lock:
                evict_keys = self.cpu_cache_policy.get_evict_candidates(
                    self.cpu_cache, num_candidates=num_candidates
                )

                # HACK: We assume batch_size=num_layers here.
                # FIXME: We also assume if the one layer's ref_count > 1 or pinned,
                # then the other layers are also ref_count > 1 or
                # pinned in the cpu memory. This might not be true.
                if evict_keys:
                    evict_keys_count += len(evict_keys)
                    wait_other_requests = False
                    for evict_key in evict_keys:
                        evict_key_all_layer = evict_key.split_layers(batch_size)

                        # TODO(Jiayi): batched allocate is not supported through
                        # `batched_remove`. Therefore, features like usage tracking
                        # is not supported.
                        old_mem_objs = []
                        for key in evict_key_all_layer:
                            old_mem_objs.append(self.cpu_cache[key])
                            self.cpu_cache_policy.update_on_force_evict(key)
                            self.cpu_cache.pop(key, None)

                        self.cpu_memory_allocator.batched_free(old_mem_objs)

                        logger.debug(
                            f"Evicting {len(old_mem_objs)} chunks from cpu memory"
                        )

            if evict_keys:
                super()._on_evict(evict_keys)

            if wait_other_requests:
                if not busy_loop:
                    logger.debug(
                        "Not busy looping because we are not immediately able to evict"
                    )
                    break

                # TODO: make time_to_wait a config
                time_to_wait = 0.1
                logger.warning(
                    "No eviction candidates found in local cpu backend. "
                    "Local cpu memory is under pressure. "
                    f"Waiting for {time_to_wait} seconds before retrying."
                )
                # self.memory_allocator.memcheck()
                # do not hold the lock during sleep
                time.sleep(time_to_wait)

            memory_objs = self.cpu_memory_allocator.batched_allocate(
                shape, dtype, batch_size, fmt
            )
            if memory_objs:
                break

            num_attempts += 1
            logger.debug(
                f"Unable to allocate memory object after {num_attempts}"
                " attempts of local cpu backend batched_allocate()"
            )
        return memory_objs

    def get_keys(self) -> List[CacheEngineKey]:
        assert False, "MAYBE NOT USED"
        with self.cpu_lock:
            return list(self.cpu_cache.keys())

    # ==========================================
    # GPU Cache Management Methods
    # ==========================================
     
    def set_hashed_prompts(self, hashed_prompts) -> None:
        if self.gpu_config.eviction_strategy.lower() == "naive_belady":
            self.eviction_strategy.set_positions(hashed_prompts)

    def _register_cleanup(self):
        """注册清理回调，确保统计信息输出"""
        if self._cleanup_registered:
            return
        
        import atexit
        import signal
        
        atexit.register(self._cleanup_on_exit)
        self._cleanup_registered = True
        

        def signal_handler(signum, frame):
            logger.info(f"Received signal {signum}, cleaning up...")
            self._cleanup_on_exit()
            signal.signal(signum, signal.SIG_DFL)
            os.kill(os.getpid(), signum)
        
        signal.signal(signal.SIGTERM, signal_handler)
        signal.signal(signal.SIGINT, signal_handler)
    
    def _cleanup_on_exit(self):
        """退出时的清理函数"""
        try:
            logger.info("Running cleanup on exit...")
            self.close()
        except Exception as e:
            logger.error(f"Error during cleanup: {e}")
            print(f"[ERROR] Cleanup failed: {e}", flush=True)
    
    def gpu_cache_stats(self) -> dict:
        """获取GPU缓存的当前统计信息"""
        if not self.gpu_statistics:
            return {}
        
        return {
            "total_entries": len(self.gpu_cache),
            "total_size_mb": (self.gpu_cache_size - self.gpu_available_size) / 1024**2,
            "available_size_mb": self.gpu_available_size / 1024**2,
            
            # 命中统计
            "gpu_hit_count": self.gpu_statistics.gpu_hit_count,
            "cpu_hit_count": self.gpu_statistics.cpu_hit_count,
            "disk_hit_count": self.gpu_statistics.disk_hit_count,
            "total_hit_count": self.gpu_statistics.total_hit_count,
            
            # 导入统计
            "runtime_to_gpu_count": self.gpu_statistics.runtime_to_gpu_count,
            "cpu_to_gpu_count": self.gpu_statistics.cpu_to_gpu_count,
            "disk_to_gpu_count": self.gpu_statistics.disk_to_gpu_count,
            
            # Miss统计
            "gpu_miss_count": self.gpu_statistics.gpu_miss_count,
            "cpu_miss_count": self.gpu_statistics.cpu_miss_count,
            "total_miss_count": self.gpu_statistics.total_miss_count,
            
            # 性能指标
            "gpu_hit_rate": self.gpu_statistics.hit_rate,
            "eviction_count": self.gpu_statistics.eviction_count,
            "memory_utilization": self.gpu_statistics.memory_utilization,
        }
    
    def clear_gpu_cache(self) -> int:
        with self.gpu_lock:
            cleared_count = len(self.gpu_cache)
            self.gpu_cache.clear()
            self.gpu_available_size = self.gpu_cache_size
            
            if self.gpu_statistics:
                self.gpu_statistics.total_entries = 0
                self.gpu_statistics.total_size_bytes = 0
            
            logger.info(f"Cleared {cleared_count} entries from GPU cache")
            return cleared_count
    
    def _create_eviction_strategy(self, strategy_name: str) -> GPUEvictionStrategy:
        strategy_name = strategy_name.lower()
        if strategy_name == "lru":
            return LRUEvictionStrategy()
        elif strategy_name == "fifo":
            return FIFOEvictionStrategy()
        elif strategy_name == "random":
            return RandomEvictionStrategy()
        elif strategy_name == "naive_belady":
            return NaiveBeladyEvictionStrategy()
        else:
            logger.warning(f"Unknown eviction strategy: {strategy_name}, using LRU")
            return LRUEvictionStrategy()
    
    def _load_cache_index(self, prompt_cache_dir: str) -> None:
        """从磁盘加载缓存索引（只加载元信息，不加载tensor）"""
        index_path = os.path.join(prompt_cache_dir, "index.jsonl")
        assert os.path.isfile(index_path), f"GPU cache index not found: {index_path}"
        
        try:
            with open(index_path, "r", encoding="utf-8") as f:
                raw_index = f.read()

            for line in raw_index.splitlines():
                stripped_line = line.strip()
                if stripped_line:
                    meta = json.loads(stripped_line)
                    key_str = meta.get("key")
                    self.disk_cache_metainfo[key_str] = meta
        except Exception as e:
            logger.error(f"Failed to load cache index: {e}")

    def clear(self) -> int:
        clear_keys = []
        num_cleared_tokens = 0
        with self.cpu_lock:
            for key in self.cpu_cache:
                memory_obj = self.cpu_cache[key]
                if memory_obj.can_evict:
                    continue
                clear_keys.append(key)
                num_cleared_tokens += memory_obj.get_num_tokens()

        # TODO(Jiayi): might not be accurate if we don't calculate
        # `num_cleared_token` and remove the keys in an atomic way.
        self.batched_remove(clear_keys)
        if clear_keys:
            super()._on_evict(clear_keys)

        return num_cleared_tokens

    def close(self) -> None:
        self.clear()
        if self.gpu_cache:
            self.gpu_cache.clear()        
        if self.gpu_statistics:
            self.gpu_statistics._auto_output_stats("gpu_cache_stats.json")
    
    def reset_access_info(self):
        self.access_info = [{}, {}, {}]  # GPU, CPU, Disk
    
    def record_access(self, cache_key, hit_pos):
        if not cache_key in self.access_info[hit_pos]:
            self.access_info[hit_pos][cache_key] = 1
        else:
            self.access_info[hit_pos][cache_key] += 1
    
    def update_cache(self):
        cache_infos = [] # (key, utility_score, size, current_level, hit_times)
        with self.gpu_lock, self.cpu_lock:
            for key, entry in self.gpu_cache.items():
                hit_times=self.access_info[0].get(key, 0)
                # metrics = self.decision_engine.calculate_chunk_benefit(
                #     chunk_hash=key.chunk_hash,
                #     num_tokens=entry.memory_obj.get_num_tokens(),
                #     size_bytes=entry.size,
                #     hit_times=hit_times,
                # )
                cache_infos.append((key, hit_times, entry.size, POS_GPU_CACHE, hit_times))
        
            for key, memory_obj in self.cpu_cache.items():
                hit_times=self.access_info[1].get(key, 0)
                # metrics = self.decision_engine.calculate_chunk_benefit(
                #     chunk_hash=key.chunk_hash,
                #     num_tokens=entry.get_num_tokens(),
                #     size_bytes=entry.get_size_bytes(),
                #     hit_times=hit_times,
                # )
                memory_size = memory_obj.tensor.element_size() * memory_obj.tensor.numel()
                cache_infos.append((key, hit_times, memory_size, POS_CPU_CACHE, hit_times))
            for disk_key in self.access_info[2]:
                hit_times=self.access_info[2].get(disk_key, 0)
                key_str = disk_key.to_string().split("/")[-1]
                disk_meta = self.disk_cache_metainfo.get(key_str, {})
                disk_size = disk_meta.get("nbytes", 0)
                shape = disk_meta.get("shape", [])
                num_tokens = shape[1] if len(shape) > 1 else 0
                # metrics = self.decision_engine.calculate_chunk_benefit(
                #     chunk_hash=disk_key.chunk_hash,
                #     num_tokens=num_tokens,
                #     size_bytes=disk_size,
                #     hit_times=hit_times,
                # )
                cache_infos.append((disk_key, hit_times, disk_size, POS_DISK_CACHE, hit_times))
            
            cache_infos.sort(key=lambda x: x[1], reverse=True)

            gpu_allocated_size = 0
            cpu_allocated_size = 0
            keys_gpu_keep = set()
            keys_gpu2cpu = set()
            keys_gpu_free = set()
            keys_cpu2gpu = set()
            keys_cpu_keep = set()
            keys_cpu_free = set()
            keys_disk2gpu = set()
            keys_disk2cpu = set()
            lst_cache_id = len(cache_infos)

            for cache_key, cache_score, cache_size, cache_pos, cache_hit in cache_infos:
                if gpu_allocated_size + cache_size > self.gpu_cache_size:
                    break

                if (cache_pos == POS_GPU_CACHE):  # already in GPU                
                    keys_gpu_keep.add(cache_key)
                    gpu_allocated_size += cache_size
                elif (cache_hit > 0): # hit
                    gpu_allocated_size += cache_size
                    if cache_pos == POS_CPU_CACHE:  # in CPU
                        keys_cpu2gpu.add(cache_key)
                    elif cache_pos == POS_DISK_CACHE:  # in Disk
                        keys_disk2gpu.add(cache_key)
            print(f"total_cache_infos: {len(cache_infos)} === {len(self.gpu_cache)} + {len(self.cpu_cache)} ||| {len(self.access_info[0])} + {len(self.access_info[1])} + {len(self.access_info[2])}")

            _tmp_key_set = set(self.gpu_cache.keys()) | set(self.cpu_cache.keys())
            print(f"{len(_tmp_key_set)}  {len(self.gpu_cache)}  {len(self.cpu_cache)}")

            print(f"[DEBUG] Initial GPUGPUGPU Update Summary:")
            print(f"  total_cache_infos: {len(cache_infos)} <= {lst_cache_id}")
            print(f"  keys_gpu2cpu: {len(keys_gpu2cpu)}")
            print(f"  keys_gpu_keep: {len(keys_gpu_keep)}")
            print(f"  keys_gpu_free: {len(keys_gpu_free)}")
            print(f"  keys_cpu2gpu: {len(keys_cpu2gpu)}")
            print(f"  keys_cpu_keep: {len(keys_cpu_keep)}")
            print(f"  keys_cpu_free: {len(keys_cpu_free)}")
            print(f"  keys_disk2gpu: {len(keys_disk2gpu)}")
            print(f"  keys_disk2cpu: {len(keys_disk2cpu)}")
            print(f"  gpu_allocated_size: {gpu_allocated_size} / {self.gpu_cache_size}")
            print(f"  cpu_allocated_size: {cpu_allocated_size} / {self.cpu_cache_size}")
            
            for cache_key in self.access_info[0]:
                if cache_key not in keys_gpu_keep:
                    keys_gpu2cpu.add(cache_key)
                    cpu_allocated_size += self.gpu_cache[cache_key].size
            
            for cache_key in self.access_info[1]:
                if cache_key not in keys_cpu2gpu:
                    keys_cpu_keep.add(cache_key)
                    cache_size = self.cpu_cache[cache_key].tensor.element_size() * self.cpu_cache[cache_key].tensor.numel()
                    cpu_allocated_size += cache_size
            
            for cache_key in self.access_info[2]:
                if cache_key not in keys_disk2gpu:
                    keys_disk2cpu.add(cache_key)
                    cpu_allocated_size += self.disk_cache_metainfo[cache_key.to_string().split("/")[-1]]["nbytes"]
            
            print(f"[DEBUG] Initial Cache Update Summary:")
            print(f"  total_cache_infos: {len(cache_infos)} <= {lst_cache_id}")
            print(f"  keys_gpu2cpu: {len(keys_gpu2cpu)}")
            print(f"  keys_gpu_keep: {len(keys_gpu_keep)}")
            print(f"  keys_gpu_free: {len(keys_gpu_free)}")
            print(f"  keys_cpu2gpu: {len(keys_cpu2gpu)}")
            print(f"  keys_cpu_keep: {len(keys_cpu_keep)}")
            print(f"  keys_cpu_free: {len(keys_cpu_free)}")
            print(f"  keys_disk2gpu: {len(keys_disk2gpu)}")
            print(f"  keys_disk2cpu: {len(keys_disk2cpu)}")
            print(f"  gpu_allocated_size: {gpu_allocated_size} / {self.gpu_cache_size}")
            print(f"  cpu_allocated_size: {cpu_allocated_size} / {self.cpu_cache_size}")
            
            _cpu_key_set = set(self.cpu_cache.keys())
            print(f">>>>> {len(_cpu_key_set)}  {len(self.cpu_cache)}")
            
            assert len(keys_disk2cpu) + len(keys_disk2gpu) == len(self.access_info[2]), "Disk keys mismatch"
            assert cpu_allocated_size <= self.cpu_cache_size, "CPU cache over-allocated"

            _cnt1 = 0
            _cnt2 = 0
            _cnt3 = 0
            for cache_id in range(len(cache_infos)):
                cache_info = cache_infos[cache_id]
                cache_size = cache_info[2]
                cache_key = cache_info[0]

                if (cache_key in keys_cpu2gpu) or (cache_key in keys_cpu_keep):
                    _cnt1 += 1
                    continue
                if (cache_key in keys_gpu2cpu) or (cache_key in keys_gpu_keep):
                    _cnt3 += 1
                    continue
                if (cache_key in keys_gpu2cpu) or (cache_key in keys_gpu_keep) or (cache_key in keys_cpu2gpu) or (cache_key in keys_cpu_keep) or (cache_key in keys_disk2gpu) or (cache_key in keys_disk2cpu):
                    continue

                if cpu_allocated_size + cache_size > self.cpu_cache_size:
                    lst_cache_id = cache_id
                    break
                
                assert cache_info[4] == 0, "HIT chunk should already be handled"
                assert cache_info[3] != 2, "Disk chunk should already be handled"

                if cache_info[3] == 0:
                    keys_gpu2cpu.add(cache_key)
                else:
                    _cnt2 += 1
                    keys_cpu_keep.add(cache_key)
                cpu_allocated_size += cache_size
            print(f"{_cnt1}  ||  {_cnt2}  ||  {_cnt3}", flush=True)
            for cache_id in range(lst_cache_id, len(cache_infos)):
                cache_info = cache_infos[cache_id]
                cache_key = cache_info[0]
                if (cache_key in keys_gpu2cpu) or (cache_key in keys_cpu_keep) or (cache_key in keys_disk2cpu) or (cache_key in keys_gpu_keep) or (cache_key in keys_cpu2gpu) or (cache_key in keys_disk2gpu):
                    continue
                assert cache_info[4] == 0, "HIT chunk should already be handled"
                assert cache_info[3] != 2, "Disk chunk should already be handled"

                if cache_info[3] == 0:
                    keys_gpu_free.add(cache_key)
                else:
                    keys_cpu_free.add(cache_key)

            print(f"[DEBUG] Cache Update Summary:")
            print(f"  total_cache_infos: {len(cache_infos)} <= {lst_cache_id}")
            print(f"  keys_gpu2cpu: {len(keys_gpu2cpu)}")
            print(f"  keys_gpu_keep: {len(keys_gpu_keep)}")
            print(f"  keys_gpu_free: {len(keys_gpu_free)}")
            print(f"  gpu_items: {len(self.gpu_cache)}")
            print(f"  keys_cpu2gpu: {len(keys_cpu2gpu)}")
            print(f"  keys_cpu_keep: {len(keys_cpu_keep)}")
            print(f"  keys_cpu_free: {len(keys_cpu_free)}")
            print(f"  cpu_items: {len(self.cpu_cache)}")
            print(f"  keys_disk2gpu: {len(keys_disk2gpu)}")
            print(f"  keys_disk2cpu: {len(keys_disk2cpu)}")

            assert len(keys_gpu2cpu) + len(keys_gpu_keep) + len(keys_gpu_free) == len(self.gpu_cache), "GPU cache keys mismatch"
            assert len(keys_cpu2gpu) + len(keys_cpu_keep) + len(keys_cpu_free) == len(self.cpu_cache), "CPU cache keys mismatch"

            ### Execute the cache updates
            for cache_key in keys_gpu_free:
                assert cache_key in self.gpu_cache
                entry = self.gpu_cache.pop(cache_key)
                self.gpu_available_size += entry.size
                entry.memory_obj.ref_count_down() # TODO: 确保删除
        
            for cache_key in keys_cpu_free:
                assert cache_key in self.cpu_cache
                memory_obj = self.cpu_cache.pop(cache_key)
                self.cpu_available_size += memory_obj.tensor.element_size() * memory_obj.tensor.numel()
                memory_obj.ref_count_down() # TODO: 确保删除

            for cache_key in keys_gpu2cpu:
                assert cache_key in self.gpu_cache
                entry = self.gpu_cache.pop(cache_key)
                src_memory_obj = entry.memory_obj
                dst_memory_obj = self.cpu_memory_allocator.allocate(
                    src_memory_obj.tensor.shape, 
                    src_memory_obj.tensor.dtype, 
                    MemoryFormat.KV_2TD)
                dst_memory_obj.tensor.copy_(src_memory_obj.tensor.to('cpu', non_blocking=False))
                self.cpu_cache[cache_key] = dst_memory_obj
                self.cpu_available_size -= entry.size
                src_memory_obj.ref_count_down()
                self.gpu_available_size += entry.size
                
            for cache_key in keys_cpu2gpu: # TODO: 允许各保留一份
                assert cache_key in self.cpu_cache
                src_memory_obj = self.cpu_cache.pop(cache_key)
                dst_memory_obj = self.gpu_memory_allocator.allocate(
                    src_memory_obj.tensor.shape, 
                    src_memory_obj.tensor.dtype, 
                    MemoryFormat.KV_2TD)
                dst_memory_obj.tensor.copy_(src_memory_obj.tensor.to(self.device, non_blocking=False))
                dst_memory_size = dst_memory_obj.tensor.element_size() * dst_memory_obj.tensor.numel()
                self.gpu_cache[cache_key] = CacheEntry(
                    key=cache_key,
                    memory_obj=dst_memory_obj,
                    size=dst_memory_size,
                    access_time=time.perf_counter(),
                    access_count=1,
                )
                self.gpu_available_size -= dst_memory_size
                src_memory_obj.ref_count_down()
                self.cpu_available_size += dst_memory_size

            for cache_key in keys_disk2gpu:
                key_str = cache_key.to_string().split("/")[-1]
                meta = self.disk_cache_metainfo[key_str]
                size_bytes = meta.get("nbytes", 0)
                assert self.gpu_available_size >= size_bytes
                memory_obj = self._load_disk_to_gpu(cache_key, force=True)
                assert memory_obj is not None, "Failed to load disk to gpu"
                memory_size = memory_obj.tensor.element_size() * memory_obj.tensor.numel()
                entry = CacheEntry(
                    key=cache_key,
                    memory_obj=memory_obj,
                    size=memory_size,
                    access_time=time.perf_counter(),
                    access_count=1,
                )
                self.gpu_cache[cache_key] = entry
                self.gpu_available_size -= entry.size
        
            for cache_key in keys_disk2cpu:
                key_str = cache_key.to_string().split("/")[-1]
                meta = self.disk_cache_metainfo[key_str]
                size_bytes = meta.get("nbytes", 0)
                assert self.cpu_available_size >= size_bytes
                memory_obj = self._load_disk_to_cpu(cache_key, force=True)
                assert memory_obj is not None, "Failed to load disk to cpu"
                self.cpu_cache[cache_key] = memory_obj
                self.cpu_available_size -= size_bytes
        
        self.reset_access_info()
    
    def _load_disk_to_gpu(self, key: CacheEngineKey, force: bool = False) -> Optional[MemoryObj]:
        key_str = key.to_string().split("/")[-1]
        meta = self.disk_cache_metainfo[key_str]
        fmt_str = meta.get("fmt", "KV_2TD")
        if hasattr(MemoryFormat, fmt_str):
            memory_format = getattr(MemoryFormat, fmt_str)
        else:
            memory_format = MemoryFormat.KV_2TD
        
        file_path = os.path.join(self.prompt_cache_dir, meta["file"])
        shape = tuple(meta["shape"])
        dtype = getattr(torch, meta["dtype"].replace("torch.", ""))            
        with open(file_path, "rb") as f:
            byte_data = f.read()            
        temp_tensor = torch.frombuffer(
            bytearray(byte_data), dtype=torch.uint8
        ).view(dtype).reshape(shape) # TODO: 设置pin memory

        memory_obj = self.gpu_memory_allocator.allocate(
            temp_tensor.shape,
            temp_tensor.dtype,
            memory_format)
        assert memory_obj is not None, "Failed to allocate memory in _load_disk_to_gpu"
        memory_obj.tensor.copy_(temp_tensor)
        memory_obj.ref_count_up()            
        return memory_obj
    
    def _load_disk_to_cpu(self, key: CacheEngineKey, force: bool = False) -> Optional[MemoryObj]:
        key_str = key.to_string().split("/")[-1]
        meta = self.disk_cache_metainfo[key_str]
        fmt_str = meta.get("fmt", "KV_2TD")
        if hasattr(MemoryFormat, fmt_str):
            memory_format = getattr(MemoryFormat, fmt_str)
        else:
            memory_format = MemoryFormat.KV_2TD
        
        file_path = os.path.join(self.prompt_cache_dir, meta["file"])
        shape = tuple(meta["shape"])
        dtype = getattr(torch, meta["dtype"].replace("torch.", ""))            
        with open(file_path, "rb") as f:
            byte_data = f.read()            
        temp_tensor = torch.frombuffer(
            bytearray(byte_data), dtype=torch.uint8
        ).view(dtype).reshape(shape) # TODO: 设置pin memory

        memory_obj = self.cpu_memory_allocator.allocate(
            temp_tensor.shape,
            temp_tensor.dtype,
            memory_format)
        assert  memory_obj is not None, "Failed to allocate memory in _load_disk_to_cpu"
        memory_obj.tensor.copy_(temp_tensor)
        memory_obj.ref_count_up()
        return memory_obj