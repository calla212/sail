# SPDX-License-Identifier: Apache-2.0
# Standard
import array
import hashlib
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple
import os
import json
import asyncio
import threading
from abc import ABC, abstractmethod
from collections import OrderedDict
import time

# Third Party
import torch

# First Party
from lmcache.logging import init_logger
from lmcache.utils import CacheEngineKey, _lmcache_nvtx_annotate
from lmcache.v1.memory_management import (
    MemoryAllocatorInterface,
    MemoryFormat,
    MemoryObj,
)
from lmcache.v1.storage_backend.abstract_backend import AllocatorBackendInterface
from lmcache.v1.config import LMCacheEngineConfig

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.cache_controller.worker import LMCacheWorker

logger = init_logger(__name__)

@dataclass
class PromptCacheEntry:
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


class CacheStatistics:
    def __init__(self, outpu_path = None):
        self.creation_time = time.perf_counter()
        self.total_entries = 0
        self.total_size_bytes = 0
        self.hit_count = 0
        self.miss_count = 0
        self.eviction_count = 0
        self.written_count = 0
        self.written_size_bytes = 0
        self.total_access_time = 0.0
        self.max_cache_size = 0
        if outpu_path is not None:
            self.output_path = outpu_path
        else:
            self.output_path = "/hpc2hdd/home/hyin744/Program/prefix/logs/gpu_cache_stats.json"

        import atexit
        print(f"register atexit function")
        atexit.register(self._auto_output_stats)
    
    def __del__(self):
        print(f"[DEBUG] CacheStatistics 析构函数被调用", flush=True)
        try:
            self._auto_output_stats()
        except Exception as e:
            print(f"[ERROR] 析构函数中调用 _auto_output_stats 失败: {e}", flush=True)

    @property
    def hit_rate(self) -> float:
        total_requests = self.hit_count + self.miss_count
        return self.hit_count / total_requests if total_requests > 0 else 0.0
    
    @property
    def memory_utilization(self) -> float:
        return self.total_size_bytes / self.max_cache_size if self.max_cache_size > 0 else 0.0
    
    @property
    def average_access_time(self) -> float:
        total_accesses = self.hit_count + self.miss_count
        return self.total_access_time / total_accesses if total_accesses > 0 else 0.0
    
    @property
    def eviction_rate(self) -> float:
        total_operations = self.hit_count + self.miss_count + self.eviction_count
        return self.eviction_count / total_operations if total_operations > 0 else 0.0
    
    @property
    def uptime_seconds(self) -> float:
        return time.perf_counter() - self.creation_time
    
    def _auto_output_stats(self) -> None:
        logger.info(f"Output gpu cache stats to {self.output_path}")
        stats_lines = [
            "=" * 60,
            "CACHE STATISTICS REPORT",
            "=" * 60,
            f"Uptime: {self.uptime_seconds:.2f} seconds",
            "",
            "CACHE CAPACITY:",
            f"  Max Size: {self.max_cache_size / (1024**2):.2f} MB",
            f"  Current Size: {self.total_size_bytes / (1024**2):.2f} MB",
            f"  Memory Utilization: {self.memory_utilization:.2%}",
            "",
            "CACHE ENTRIES:",
            f"  Total Entries: {self.total_entries}",
            "",
            "ACCESS PATTERNS:",
            f"  Total Requests: {self.hit_count + self.miss_count}",
            f"  Cache Hits: {self.hit_count}",
            f"  Cache Misses: {self.miss_count}",
            f"  Hit Rate: {self.hit_rate:.2%}",
            "",
            "EVICTION STATISTICS:",
            f"  Total Evictions: {self.eviction_count}",
            f"  Eviction Rate: {self.eviction_rate:.2%}",
            "",
            "PERFORMANCE METRICS:",
            f"  Average Access Time: {self.average_access_time:.4f} seconds",
            f"  Requests per Second: {(self.hit_count + self.miss_count) / max(self.uptime_seconds, 1):.2f}",
            "=" * 60
        ]
        print("\n".join(stats_lines), flush=True)

        stats_dict = {
            "total_entries": self.total_entries,
            "total_size_bytes": self.total_size_bytes,
            "hit_count": self.hit_count,
            "miss_count": self.miss_count,
            "eviction_count": self.eviction_count,
            "written_count": self.written_count,
            "written_size_bytes": self.written_size_bytes,
            "total_access_time": self.total_access_time,
            "max_cache_size": self.max_cache_size,
            "creation_time": self.creation_time,
            "hit_rate": self.hit_rate,
            "memory_utilization": self.memory_utilization,
            "average_access_time": self.average_access_time,
            "eviction_rate": self.eviction_rate,
            "uptime_seconds": self.uptime_seconds
        }
        with open(self.output_path, 'w', encoding='utf-8') as f:
            json.dump(stats_dict, f, indent=2, ensure_ascii=False)
    
    def reset(self) -> None:
        self.total_entries = 0
        self.total_size_bytes = 0
        self.hit_count = 0
        self.miss_count = 0
        self.eviction_count = 0
        self.written_count = 0
        self.written_size_bytes = 0
        self.total_access_time = 0.0
        self.creation_time = time.perf_counter()
    
    def output(self) -> None:
        self._auto_output_stats()


class PromptCacheEvictionStrategy(ABC):
    @abstractmethod
    def select_victims(
        self, 
        cache_entries: Dict[CacheEngineKey, PromptCacheEntry],
        victims_size: int
    ) -> List[CacheEngineKey]:
        pass


class LRUEvictionStrategy(PromptCacheEvictionStrategy):
    """
    LRU（最近最少使用）驱逐策略
    """
    
    def __init__(self):
        self.access_order: OrderedDict[CacheEngineKey, float] = OrderedDict()
    
    def select_victims(
        self, 
        cache_entries: Dict[CacheEngineKey, PromptCacheEntry],
        victims_size: int
    ) -> List[CacheEngineKey]:
        victims = []
        free_size = 0
        # 按访问时间排序，最早访问的排在前面
        for key in self.access_order:
            if key not in cache_entries:
                continue
            entry = cache_entries[key]
            victims.append(key)
            free_size += entry.size
            
            # 如果释放的空间足够，停止选择
            if free_size >= victims_size:
                break
        return victims
    
    def on_cache_read(self, entry: PromptCacheEntry) -> None:
        """更新访问顺序"""
        entry.access_time = time.time()
        entry.access_count += 1
        
        # 将条目移到最后（最近访问）
        if entry.key in self.access_order:
            del self.access_order[entry.key]
        self.access_order[entry.key] = entry.access_time
    
    def on_cache_write(self, entry: PromptCacheEntry) -> None:
        """记录新插入的条目"""
        self.access_order[entry.key] = entry.access_time


class LFUEvictionStrategy(PromptCacheEvictionStrategy):
    """
    LFU（最少使用频率）驱逐策略
    """
    def select_victims(
        self, 
        cache_entries: Dict[CacheEngineKey, PromptCacheEntry],
        victims_size: int
    ) -> List[CacheEngineKey]:
        """选择使用频率最低的条目进行驱逐"""
        candidates = [
            (key, entry) for key, entry in cache_entries.items()
        ]
        candidates.sort(key=lambda x: (x[1].access_count, x[1].access_time))
        
        victims = []
        free_space = 0
        for key, entry in candidates:
            victims.append(key)
            free_space += entry.size
            if free_space >= victims_size:
                break
        return victims
    
    def on_cache_read(self, entry: PromptCacheEntry) -> None:
        """更新访问统计"""
        entry.access_time = time.time()
        entry.access_count += 1
    
    def on_cache_write(self, entry: PromptCacheEntry) -> None:
        """新条目的初始访问计数为1"""
        entry.access_count = 1


class FIFOEvictionStrategy(PromptCacheEvictionStrategy):
    def select_victims(
        self, 
        cache_entries: Dict[CacheEngineKey, PromptCacheEntry],
        victims_size: int,
    ) -> List[CacheEngineKey]:
        candidates = [(key, entry) for key, entry in cache_entries.items()]
        candidates.sort(key=lambda x: x[1].creation_time)
        victims: List[CacheEngineKey] = []
        free_size = 0
        for key, entry in candidates:
            victims.append(key)
            free_size += entry.size
            if free_size >= victims_size:
                break
        return victims
    
    def __init__(self):
        pass

    def on_cache_read(self, entry: PromptCacheEntry) -> None:
        pass
    
    def on_cache_write(self, entry: PromptCacheEntry) -> None:
        pass


class NaiveBeladyEvictionStrategy(PromptCacheEvictionStrategy):
    def __init__(self):
        """sequence_plan: [[Key in batch 1], [Key in batch 2], ... , [Key in batch n]]"""
        self.all_positions: Dict[str, List[int]] = {}

    def set_positions(self, prompts: List[List[List[int]]]) -> None:
        """
        prompts: List of prompts over time.
        Each element is a prompt represented by a list of chunk token-id lists.
        Shape: [T][num_chunks_in_prompt][chunk_len]

        For each chunk, compute its hash and record its occurrence time index (idx)
        into self.all_positions[hash].
        """
        self.all_positions = {}
        for idx, prompt_chunks in enumerate(prompts):
            for prompt_chunk in prompt_chunks:
                tokens_bytes = array.array("I", prompt_chunk).tobytes()
                hash_str = hashlib.sha256(tokens_bytes).hexdigest()
                print(f"set: {hash_str}")
                self.all_positions.setdefault(hash_str, []).append(idx)

    def _next_use_position(self, key: CacheEngineKey) -> int:
        key_str = key.chunk_hash
        assert key_str in self.all_positions

        pos = key.ref_cnt
        nxt_pos = pos + 1
        while nxt_pos < len(self.all_positions[key_str]) and self.all_positions[key_str][nxt_pos] == self.all_positions[key_str][pos]:
            nxt_pos += 1
        
        if nxt_pos >= len(self.all_positions[key_str]):
            return float("inf")

        return self.all_positions[key_str][nxt_pos]

    def select_victims(
        self,
        cache_entries: Dict[CacheEngineKey, PromptCacheEntry],
        victims_size: int,
    ) -> List[CacheEngineKey]:
        candidates: List[Tuple[str, int]] = []
        
        for key, entry in cache_entries.items():
            next_pos = self._next_use_position(key)
            candidates.append((key, next_pos))

        candidates.sort(key=lambda x: (x[1]), reverse=True)

        victims: List[CacheEngineKey] = []
        free_size = 0
        for key, _ in candidates:
            entry = cache_entries.get(key)
            if entry is None:
                continue
            victims.append(key)
            free_size += entry.size
            if free_size >= victims_size:
                break
        return victims, free_size

    def on_cache_read(self, entry: PromptCacheEntry) -> None:
        pass
    
    def on_cache_write(self, entry: PromptCacheEntry) -> None:
        pass


class RandomEvictionStrategy(PromptCacheEvictionStrategy):
    def __init__(self):
        pass
    
    def select_victims(
        self,
        cache_entries: Dict[CacheEngineKey, PromptCacheEntry],
        victims_size: int,
    ) -> List[CacheEngineKey]:
        victims: List[CacheEngineKey] = []
        free_size = 0
        import random
        random_idx = list(cache_entries.keys())
        random.shuffle(random_idx)
        for idx in random_idx:
            entry = cache_entries.get(idx)
            victims.append(idx)
            free_size += entry.size
            if free_size >= victims_size:
                break
        return victims, free_size
    
    def on_cache_read(self, entry: PromptCacheEntry) -> None:
        pass
    
    def on_cache_write(self, entry: PromptCacheEntry) -> None:
        pass


class GPUCacheBackendConfig:
    def __init__(self, config_path: str):
        import yaml
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        print(f"GPUCacheBackendConfig: {config}", flush=True)
        self.enable_statistics = config["enable_statistics"]
        self.device_memory_gb = config["device_memory_gb"]
        self.eviction_strategy = config["eviction_strategy"]
        self.num_threads = config["num_threads"]


class GPUCacheBackend(AllocatorBackendInterface):

    def __init__(
        self,
        config: LMCacheEngineConfig,
        memory_allocator: MemoryAllocatorInterface,
        dst_device: str = "cuda",
        lmcache_worker: Optional["LMCacheWorker"] = None,
    ):
        self.device = dst_device
        super().__init__(dst_device)
        self.memory_allocator = memory_allocator
        self.lmcache_worker = lmcache_worker
        self.instance_id = config.lmcache_instance_id
        self.cpu_lock = threading.RLock()

        self.stream = torch.cuda.Stream()

        self.layerwise = config.use_layerwise

        self.config = GPUCacheBackendConfig(config.gpu_cache_config_path)
        total_mem = torch.cuda.get_device_properties(self.device).total_memory
        self.devmem_size = int(self.config.device_memory_gb * 1024**3)
        self.available_size = self.devmem_size
        logger.info(f"Total GPU memory size = {total_mem / 1024 / 1024 / 1024} GB, set prompt cache size: {self.config.device_memory_gb}GB")
        
        self.eviction_strategy = self._create_eviction_strategy(self.config.eviction_strategy)
        self.prompt_cache_path = config.prompt_dump_dir
        self.prompt_cache_metainfo: Dict[str, dict] = {}
        self.prompt_cache_host: Dict[str, torch.Tensor] = {}
        index_path = os.path.join(self.prompt_cache_path, "index.jsonl")
        assert os.path.isfile(index_path)

        t0 = time.perf_counter()
        total_bytes_loaded = 0
        with open(index_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                meta = json.loads(line)
                key_str = meta.get("key")
                if key_str:
                    self.prompt_cache_metainfo[key_str] = meta
                    self.prompt_cache_host[key_str] = self._load_cpu_tensor(key_str)
                    nbytes = int(meta.get("nbytes", 0))
                    total_bytes_loaded += nbytes
            logger.info(
                f"GPUCacheBackend: loaded prompt cache with {len(self.prompt_cache_metainfo)} entries from {index_path}"
            )
        total_mb_loaded = total_bytes_loaded / (1024 * 1024)
        logger.info(f"[Disk -> CPU] load prompt cache with {len(self.prompt_cache_metainfo)} entries ({total_mb_loaded:.2f} MB) from {index_path} in {time.perf_counter() - t0} seconds")

        # Cache Pool
        self.cache_entries: Dict[CacheEngineKey, PromptCacheEntry] = {}
        self.statistics = CacheStatistics()
        self.statistics.max_cache_size = -1
        
        logger.info(
            f"Initialized GPU Cache Backend: "
            f"memory_size={self.config.device_memory_gb:.2f} GB, "
            f"device={self.device}, "
            f"strategy={self.config.eviction_strategy}, "
        )
    
    def __str__(self):
        return self.__class__.__name__

    def _create_eviction_strategy(self, strategy_name: str) -> PromptCacheEvictionStrategy:
        print(f"[Init] create eviction strategy: {strategy_name}", flush=True)
        lower_name = strategy_name.lower()
        if lower_name == "fifo":
            return FIFOEvictionStrategy()
        if lower_name == "random":
            return RandomEvictionStrategy()
        if lower_name == "naive_belady":
            return NaiveBeladyEvictionStrategy()

        logger.warning(f"Unknown eviction strategy: {strategy_name}, using Random")
        return RandomEvictionStrategy()
    
    def _update_write_statistics(self, entry: PromptCacheEntry) -> None:
        self.statistics.written_count += 1
        self.statistics.written_size_bytes += entry.size
        
    def _update_hit_statistics(self, access_time: float) -> None:
        self.statistics.hit_count += 1
        self.statistics.total_access_time += access_time
    
    def _update_miss_statistics(self, access_time: float) -> None:
        self.statistics.miss_count += 1
        self.statistics.total_access_time += access_time
    
    def _update_eviction_statistics(self, evicted_entries: int) -> None:
        self.statistics.eviction_count += evicted_entries

    def _evict_for_space(self, required_size: int) -> bool:
        victims, free_size = self.eviction_strategy.select_victims(self.cache_entries, required_size)
        
        if not victims:
            logger.warning("No suitable victims found for eviction")
            return False

        self._batched_remove_entries(victims)
        self.available_size += free_size
        logger.info(f"Evicted {len(victims)} entries with {free_size}, Current available cache size: {self.available_size}")
        return True   

    def _trigger_eviction(self, required_size: int) -> bool:
        with self.cpu_lock:
            if self.available_size >= required_size:
                return True
            required_size -= available_space
            return self._evict_for_space(required_size)
    
    def __del__(self):
        print(f"[DEBUG] GPUCacheBackend 析构函数被调用", flush=True)
        try:
            self.close()
        except Exception as e:
            logger.error(f"Error during GPUPromptCachePool cleanup: {e}")

    @_lmcache_nvtx_annotate
    def clear(self) -> int:
        with self.cpu_lock:
            count = len(self.cache_entries)
            self._batched_remove_entries(list(self.cache_entries.keys()))
            if self.config.enable_statistics:
                self.statistics.output()
            logger.info(f"Cleared all {count} cache entries")
            return count

    @_lmcache_nvtx_annotate
    def allocate(
        self,
        shape: torch.Size,
        dtype: torch.dtype,
        fmt: Optional[MemoryFormat] = None,
        eviction: bool = True,
        busy_loop: bool = True,
    ) -> Optional[MemoryObj]:
        if fmt is None:
            fmt = MemoryFormat.KV_2TD
        assert fmt == MemoryFormat.KV_2TD

        with self.cpu_lock:
            requried_size = shape.numel() * dtype.itemsize
            assert requried_size < self.devmem_size, "Not enough memory for the required prompt cache chunk."
            if self.available_size < requried_size:
                self._trigger_eviction(requried_size)
            memory_obj = self.memory_allocator.allocate(shape, dtype, fmt)
            self.available_size -= requried_size

        assert memory_obj is not None, "Failed to allocate memory for the required prompt cache chunk."
        return memory_obj
    
    @_lmcache_nvtx_annotate
    def batched_allocate(
        self,
        shape: torch.Size,
        dtype: torch.dtype,
        batch_size: int,
        fmt: MemoryFormat = MemoryFormat.KV_2LTD,
        eviction: bool = True,
        busy_loop = False
    ) -> Optional[List[MemoryObj]]:
        if fmt is None:
            fmt = MemoryFormat.KV_2TD
        assert fmt == MemoryFormat.KV_2TD

        with self.cpu_lock:
            requried_size = shape.numel() * dtype.itemsize * batch_size
            if self.available_size < requried_size:
                self._trigger_eviction(requried_size)
            memory_objs = self.memory_allocator.batched_allocate(shape, dtype, batch_size, fmt)
            self.available_size -= requried_size

        assert memory_objs is not None, "Failed to allocate memory for the required prompt cache chunk."
        return memory_objs
    
    def contains(self, key: CacheEngineKey, pin: bool = False) -> bool:
        with self.cpu_lock:
            meta = self.prompt_cache_metainfo.get(key.to_string(), None)
            # TODO: Prefetch here
            if meta == None:
                return False
            else: # TODO: 计算re-compute收益是否足够大
                return True

    def _put(self, key: CacheEngineKey) -> bool:
        with self.cpu_lock:
            key_str = key.to_string()
            print(f"[GPUCacheBackend] _put {key_str}", flush=True)
            cpu_tensor = self.prompt_cache_host.get(key_str)
            assert cpu_tensor is not None

            required_size = cpu_tensor.numel() * cpu_tensor.itemsize
            memory_obj = self.allocate(
                shape=cpu_tensor.shape,
                dtype=cpu_tensor.dtype,
            )
            if memory_obj is None:
                return False

            memory_obj.tensor.copy_(cpu_tensor.to(self.device, non_blocking=False))
            entry = PromptCacheEntry(
                key=key,
                memory_obj=memory_obj,
                size=required_size,
                access_time=time.perf_counter(),
                access_count=1,
            )
            memory_obj.ref_count_up()
            self.cache_entries[key] = entry
            if self.config.enable_statistics:
                self._update_write_statistics(entry)
            
            self.eviction_strategy.on_cache_write(entry)
            return True

    def get_blocking(self, key: CacheEngineKey) -> Optional[MemoryObj]:
        print(f"[GPUCacheBackend] get_blocking {key.to_string()}", flush=True)
        with self.cpu_lock:
            start_time = time.perf_counter()
            if key not in self.cache_entries: # TODO: 增加判断，读入or重算
                is_hit = False
                self._put(key)
            else:
                is_hit = True
            entry = self.cache_entries.get(key)
            if is_hit:
                self._update_hit_statistics(time.perf_counter() - start_time)    
            else:
                self._update_miss_statistics(time.perf_counter() - start_time)
            self.eviction_strategy.on_cache_read(entry)
            print(f"[debug ] getblocking yield ==> {entry.memory_obj}", flush=True)
            return entry.memory_obj
    
    async def batched_get_non_blocking( # TODO: 这部分需要确认！
        self,
        lookup_id: str,
        keys: list[CacheEngineKey],
    ) -> list[MemoryObj]:
        print(f"[GPUCacheBackend] bbbatched_get_non_blocking {len(keys)} keys", flush=True)
        mem_objs = []
        with self.cpu_lock:
            for key in keys:
                mem_objs.append(self.get_blocking(key))
        return mem_objs

    async def batched_async_contains( # TODO: 这部分还没有改！
        self,
        lookup_id: str,
        keys: List[CacheEngineKey],
        pin: bool = False,
    ) -> int:
        num_hit_chunks = 0
        with self.cpu_lock:
            for key in keys:
                if key not in self.cache_entries:
                    return num_hit_chunks
                num_hit_chunks += 1
        return num_hit_chunks

    def get_keys(self) -> List[CacheEngineKey]:
        with self.cpu_lock:
            return list(self.cache_entries.keys())

    def exists_in_put_tasks(self, key: CacheEngineKey) -> bool:
        return False

    def submit_put_task(self, key: CacheEngineKey, memory_obj: MemoryObj) -> Optional[Future]:  # TODO: 这部分需要确认，没有提交kvadmitmsg
        with self.cpu_lock:
            if key in self.cache_entries:
                return None
        self._put(key)
        return None

    def batched_submit_put_task( # TODO: 这部分需要确认，没有提交kvadmitmsg
        self,
        keys: Sequence[CacheEngineKey],
        memory_objs: List[MemoryObj],
        transfer_spec=None,
    ) -> None:
        # Keep behavior simple: ensure keys are present in GPU cache
        for key in keys:
            self.submit_put_task(key, memory_obj=None)  # type: ignore[arg-type]

    def remove(self, key: CacheEngineKey, force: bool = True) -> bool:
        assert False
        return True

    def _load_cpu_tensor(self, key: str) -> torch.Tensor:
        assert self.prompt_cache_path is not None
        meta = self.prompt_cache_metainfo[key]
        
        path = os.path.join(self.prompt_cache_path, meta["file"])
        nbytes = int(meta.get("nbytes", 0)) or None
        shape = tuple(meta["shape"])  # type: ignore
        dtype_str = str(meta["dtype"]).replace("torch.", "")
        torch_dtype = getattr(torch, dtype_str)

        with open(path, "rb") as f:
            raw = f.read()

        assert len(raw) == nbytes, f"File size mismatch for {path}: {len(raw)} != {nbytes}"

        tensor = torch.frombuffer(raw, dtype=torch_dtype)
        cpu_tensor = tensor.reshape(shape).clone(memory_format=torch.contiguous_format).contiguous()
        cpu_tensor = cpu_tensor.pin_memory()
        return cpu_tensor

    def close(self) -> None:
        logger.info("Closing GPU Cache Backend...")
        # 确保在关闭前输出统计信息
        self.clear()
        logger.info("GPU Cache Backend closed successfully")
    
    def __repr__(self) -> str:
        return (
            f"GPUCacheBackend(device={self.device}, evictrion_strategy={self.eviction_strategy}) | max_size = {self.devmem_size} | available_cache_size = {self.available_size}"
        )
    
    def set_hashed_prompts(self, prompts: list[list[list[int]]]) -> None:
        if self.config.eviction_strategy.lower() == "naive_belady":
            self.eviction_strategy.set_positions(prompts)

    def pin(self):
        pass

    def unpin(self):
        pass

    def touch_cache(self):
        assert False, "Not implemented"
        return
