# SPDX-License-Identifier: Apache-2.0
# Standard
import time
from typing import Optional, Union

# Third Party
import torch

# First Party
from lmcache.logging import init_logger
from lmcache.v1.compute.attention.metadata import LMCAttnMetadata
from lmcache.v1.compute.blend.metadata import LMCBlendCommonMetadata, LMCBlendMetadata
from lmcache.v1.compute.models.utils import infer_model_from_vllm
from lmcache.v1.config import LMCacheEngineConfig

# from lmcache.v1.compute.blend.instrumentation import RecomputeInstrumentation
from lmcache.v1.compute.blend.policy import TokenSelectionPolicy, create_policy

logger = init_logger(__name__)


MEM_MONTIORING = False  # switch for memory monitoring
MEM_RECORD = True

class LMCBlender:
    """
    Cache-blender backend for LMCache.
    This backend uses the Blender implementation for efficient blending computation.
    """

    def __init__(
        self,
        cache_engine,
        gpu_connector,
        vllm_model,
        config: LMCacheEngineConfig,
    ):
        self.cache_engine = cache_engine
        self.gpu_connector = gpu_connector

        enable_sparse = False
        if config.extra_config is not None:
            enable_sparse = config.extra_config.get("enable_sparse", False)

        self.layerwise_model = infer_model_from_vllm(vllm_model, self, enable_sparse)

        # NC for recomp: Pluggable token-selection policy (CacheBlend / CacheCraft-lite / FusionRAG-QG)
        
        self.token_selection_policy: TokenSelectionPolicy = create_policy(
            config, vllm_model=vllm_model
        )
        self.reqmeta_manager = self.cache_engine.req_metadata_manager
        ##########

        # TODO: remove this hardcode
        self.num_layers = len(vllm_model.model.layers)

        # TODO(Jiayi): support threshold-based blending
        # TODO(Jiayi): support different ratios for different layers
        # TODO(Jiayi): support "skipping blending if hit too short"
        self.common_metadata = LMCBlendCommonMetadata(
            check_layers=config.blend_check_layers,
            recomp_ratios=config.blend_recompute_ratios,
            thresholds=config.blend_thresholds,
        )

        # This will be set during the blending process
        self.metadata = LMCBlendMetadata(
            imp_indices=None,
            attn_mask=None,
            positions=None,
        )

        self.device = next(vllm_model.parameters()).device
        self.batch_metadata = None
        self.enable_profiling = False        
        if False: # switch_profiling
            self.reset_profiling_stats()

    def batch_process_qkv_v0(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        residual: torch.Tensor,
        layer_id: int,
        attn_output: Optional[torch.Tensor],
        attn_metadata: LMCAttnMetadata,
    ):
        old_k, old_v = self.gpu_connector.batch_get_kv(layer_id)

        if attn_output is None:
            attn_output = torch.empty(
                q.shape,
                dtype=q.dtype,
                device=q.device,
            )
            print(f"[BLEND_MEM]   Created attn_output: shape={attn_output.shape}, size={attn_output.element_size() * attn_output.numel() / 1024**2:.4f}MB", flush=True)

        print(f"[beg shape {layer_id}] qshape={q.shape}, kshape={k.shape}, vshape={v.shape}, residualshape={residual.shape}, attn_outputshape={attn_output.shape}, old_kshape={old_k.shape}, old_vshape={old_v.shape}", flush=True)

        all_positions = []
        start_locs_q = attn_metadata.query_start_loc.cpu().tolist()
        start_locs_kv = attn_metadata.cu_seqlens_k.cpu().tolist()
        
        for req_idx in range(self.batch_size):
            if self.batch_metadata[req_idx].positions is None:
                self.batch_metadata[req_idx].positions = torch.arange(
                    attn_metadata.seq_lens[req_idx], device=q.device, dtype=torch.int64
                )
            all_positions.append(self.batch_metadata[req_idx].positions)
        all_positions = torch.cat(all_positions, dim=0)
        
        layer = self.layerwise_model.vllm_model.model.layers[layer_id]
        attn_layer = layer.self_attn
        q, k = attn_layer.rotary_emb(all_positions, q, k)

        all_q_list = []
        all_k_list = []
        all_v_list = []
        all_residual_list = []
        all_attn_output_list = []
        all_top_indices_list = []

        if layer_id == 0 or layer_id == 31:
            print(f"[bf comp {layer_id}] mr = {torch.cuda.memory_reserved() / 1024**2:.2f} MB, mmr = {torch.cuda.max_memory_reserved() / 1024**2:.2f} MB | ma = {torch.cuda.memory_allocated() / 1024**2:.2f} MB, mma = {torch.cuda.max_memory_allocated() / 1024**2:.2f} MB", flush=True)

        for req_idx in range(self.batch_size):
            # Query indices (for current input tokens)
            start_idx_q = start_locs_q[req_idx]
            end_idx_q = start_locs_q[req_idx + 1]
            
            # KV cache indices (for historical KV cache)
            start_idx_kv = start_locs_kv[req_idx]
            end_idx_kv = start_locs_kv[req_idx + 1]
                        
            q_req = q[start_idx_q:end_idx_q]
            k_req = k[start_idx_q:end_idx_q]
            v_req = v[start_idx_q:end_idx_q]
            residual_req = residual[start_idx_q:end_idx_q]
            attn_output_req = attn_output[start_idx_q:end_idx_q]

            old_k_req = old_k[start_idx_kv:end_idx_kv]
            old_v_req = old_v[start_idx_kv:end_idx_kv]

            if layer_id in self.common_metadata.check_layers:
                diff_k = torch.sum(
                    (k_req.to(torch.float32) - old_k_req.to(torch.float32)) ** 2, dim=[1]
                )

                total_len = diff_k.shape[0]
                topk_num = int(total_len * self.common_metadata.recomp_ratios[0])
                
                top_indices = torch.topk(diff_k, k=topk_num).indices
                top_indices, _ = torch.sort(top_indices)
                
                k_req = k_req[top_indices]
                v_req = v_req[top_indices]
                q_req = q_req[top_indices]
                residual_req = residual_req[top_indices]

                self.batch_metadata[req_idx].imp_indices = top_indices
                self.batch_metadata[req_idx].positions = self.batch_metadata[req_idx].positions[top_indices]
                attn_output_req = attn_output_req[:topk_num]

                all_top_indices_list.append(top_indices)
                
                global_indices = start_idx_kv + top_indices
                old_k[global_indices] = k_req
                old_v[global_indices] = v_req
                
                all_q_list.append(q_req)
                all_k_list.append(old_k[start_idx_kv:end_idx_kv])
                all_v_list.append(old_v[start_idx_kv:end_idx_kv])
                all_residual_list.append(residual_req)
                all_attn_output_list.append(attn_output_req)
            else:
                if self.batch_metadata[req_idx].imp_indices is not None:
                    global_indices = start_idx_kv + self.batch_metadata[req_idx].imp_indices
                    old_k[global_indices] = k_req
                    old_v[global_indices] = v_req
                    
                    all_q_list.append(q_req)
                    all_k_list.append(old_k[start_idx_kv:end_idx_kv])
                    all_v_list.append(old_v[start_idx_kv:end_idx_kv])
                else:
                    all_q_list.append(q_req)
                    all_k_list.append(k_req)
                    all_v_list.append(v_req)
                
                all_residual_list.append(residual_req)
                all_attn_output_list.append(attn_output_req)
        
        if layer_id in self.common_metadata.check_layers:
            attn_metadata.update_from_top_indices(all_top_indices_list)

        if layer_id == 0 or layer_id == 31:
            print(f"[bf cat {layer_id}] mr = {torch.cuda.memory_reserved() / 1024**2:.2f} MB, mmr = {torch.cuda.max_memory_reserved() / 1024**2:.2f} MB | ma = {torch.cuda.memory_allocated() / 1024**2:.2f} MB, mma = {torch.cuda.max_memory_allocated() / 1024**2:.2f} MB", flush=True)

        q_out = torch.cat(all_q_list, dim=0) # 这里有5gb?
        k_out = torch.cat(all_k_list, dim=0)
        v_out = torch.cat(all_v_list, dim=0)
        residual_out = torch.cat(all_residual_list, dim=0)
        attn_output_out = torch.cat(all_attn_output_list, dim=0)
        
        if layer_id == 0 or layer_id == 31:
            print(f"[end bqkv {layer_id}] mr = {torch.cuda.memory_reserved() / 1024**2:.2f} MB, mmr = {torch.cuda.max_memory_reserved() / 1024**2:.2f} MB | ma = {torch.cuda.memory_allocated() / 1024**2:.2f} MB, mma = {torch.cuda.max_memory_allocated() / 1024**2:.2f} MB", flush=True)
        
        print(f"[end shape {layer_id}] qshape={q_out.shape}, kshape={k_out.shape}, vshape={v_out.shape}, residualshape={residual_out.shape}, attn_outputshape={attn_output_out.shape}, old_kshape={old_k.shape}, old_vshape={old_v.shape}", flush=True)

        return q_out, k_out, v_out, residual_out, attn_output_out, attn_metadata

    def batch_process_qkv_v1( # v1
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        residual: torch.Tensor,
        layer_id: int,
        attn_output: Optional[torch.Tensor],
        attn_metadata: LMCAttnMetadata,
    ):
        old_k, old_v = self.gpu_connector.batch_get_kv(layer_id)

        if attn_output is None:
            attn_output = torch.empty(
                q.shape,
                dtype=q.dtype,
                device=q.device,
            )

        all_positions = []
        start_locs_q = attn_metadata.query_start_loc.cpu().tolist()
        start_locs_kv = attn_metadata.cu_seqlens_k.cpu().tolist()
        
        for req_idx in range(self.batch_size):
            if self.batch_metadata[req_idx].positions is None:
                self.batch_metadata[req_idx].positions = torch.arange(
                    attn_metadata.seq_lens[req_idx], device=q.device, dtype=torch.int64
                )
            all_positions.append(self.batch_metadata[req_idx].positions)
        all_positions = torch.cat(all_positions, dim=0)
        
        layer = self.layerwise_model.vllm_model.model.layers[layer_id]
        attn_layer = layer.self_attn
        q, k = attn_layer.rotary_emb(all_positions, q, k)

        if layer_id in self.common_metadata.check_layers:
            q_length = 0
            for req_idx in range(self.batch_size):
                total_len = start_locs_q[req_idx + 1] - start_locs_q[req_idx]
                q_length += int(total_len * self.common_metadata.recomp_ratios[0])
            all_q_out = torch.empty((q_length, q.shape[1]), dtype=q.dtype, device=q.device)
        else:
            all_q_out = torch.empty_like(q)

        all_k_out = torch.empty_like(old_k)
        all_v_out = torch.empty_like(old_v)
        all_residual_out = torch.empty_like(all_q_out)
        all_attn_out = torch.empty_like(all_q_out)

        all_top_indices_list = []
        
        lst_q_pos = 0
        lst_kv_pos = 0
        
        for req_idx in range(self.batch_size):
            # Query indices (for current input tokens)
            start_idx_q = start_locs_q[req_idx]
            end_idx_q = start_locs_q[req_idx + 1]
            
            # KV cache indices (for historical KV cache)
            start_idx_kv = start_locs_kv[req_idx]
            end_idx_kv = start_locs_kv[req_idx + 1]
            kv_length = end_idx_kv - start_idx_kv
                        
            q_req = q[start_idx_q:end_idx_q]
            k_req = k[start_idx_q:end_idx_q]
            v_req = v[start_idx_q:end_idx_q]
            residual_req = residual[start_idx_q:end_idx_q]
            attn_output_req = attn_output[start_idx_q:end_idx_q]

            old_k_req = old_k[start_idx_kv:end_idx_kv]
            old_v_req = old_v[start_idx_kv:end_idx_kv]

            if layer_id in self.common_metadata.check_layers:
                diff_k = torch.sum(
                    (k_req.to(torch.float32) - old_k_req.to(torch.float32)) ** 2, dim=[1]
                )

                total_len = diff_k.shape[0]
                topk_num = int(total_len * self.common_metadata.recomp_ratios[0])
                
                top_indices = torch.topk(diff_k, k=topk_num).indices
                top_indices, _ = torch.sort(top_indices)
                
                q_req = q_req[top_indices]
                k_req = k_req[top_indices]
                v_req = v_req[top_indices]
                residual_req = residual_req[top_indices]

                self.batch_metadata[req_idx].imp_indices = top_indices
                self.batch_metadata[req_idx].positions = self.batch_metadata[req_idx].positions[top_indices]
                attn_output_req = attn_output_req[:topk_num]

                all_top_indices_list.append(top_indices)
                
                global_indices = start_idx_kv + top_indices
                old_k[global_indices] = k_req
                old_v[global_indices] = v_req
                
                all_q_out[lst_q_pos:lst_q_pos + topk_num] = q_req
                
                all_k_out[lst_kv_pos:lst_kv_pos + kv_length] = old_k[start_idx_kv:end_idx_kv]
                all_v_out[lst_kv_pos:lst_kv_pos + kv_length] = old_v[start_idx_kv:end_idx_kv]
                
                all_residual_out[lst_q_pos:lst_q_pos + topk_num] = residual_req
                all_attn_out[lst_q_pos:lst_q_pos + topk_num] = attn_output_req
                lst_q_pos += topk_num
            else:
                if self.batch_metadata[req_idx].imp_indices is not None:
                    global_indices = start_idx_kv + self.batch_metadata[req_idx].imp_indices
                    old_k[global_indices] = k_req
                    old_v[global_indices] = v_req
                        
                    all_k_out[lst_kv_pos:lst_kv_pos + kv_length] = old_k[start_idx_kv:end_idx_kv]
                    all_v_out[lst_kv_pos:lst_kv_pos + kv_length] = old_v[start_idx_kv:end_idx_kv]
                else:
                    all_k_out[lst_kv_pos:lst_kv_pos + kv_length] = k_req
                    all_v_out[lst_kv_pos:lst_kv_pos + kv_length] = v_req
                
                all_q_out[lst_q_pos:lst_q_pos + q_req.shape[0]] = q_req
                all_residual_out[lst_q_pos:lst_q_pos + residual_req.shape[0]] = residual_req
                all_attn_out[lst_q_pos:lst_q_pos + attn_output_req.shape[0]] = attn_output_req
                lst_q_pos += q_req.shape[0]
            lst_kv_pos += kv_length
        
        if layer_id in self.common_metadata.check_layers:
            attn_metadata.update_from_top_indices(all_top_indices_list)

        return all_q_out, all_k_out, all_v_out, all_residual_out, all_attn_out, attn_metadata

    def batch_process_qkv_v2(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        residual: torch.Tensor,
        layer_id: int,
        attn_output: Optional[torch.Tensor],
        attn_metadata: LMCAttnMetadata,
    ):
        old_k, old_v = self.gpu_connector.batch_get_kv(layer_id)
        if attn_output is None:
            attn_output = torch.empty(
                q.shape,
                dtype=q.dtype,
                device=q.device,
            )

        all_positions = []
        # query_start_loc=cu_seqlens,
        # seq_lens=seq_lens,
        # cu_seqlens_k=cu_seqlens,
        start_locs_q = attn_metadata.query_start_loc.cpu().tolist()
        start_locs_kv = attn_metadata.cu_seqlens_k.cpu().tolist()
        
        for req_idx in range(self.batch_size):
            if self.batch_metadata[req_idx].positions is None:
                self.batch_metadata[req_idx].positions = torch.arange(
                    attn_metadata.seq_lens[req_idx], device=q.device, dtype=torch.int64
                )
            all_positions.append(self.batch_metadata[req_idx].positions)
        all_positions = torch.cat(all_positions, dim=0)
        
        layer = self.layerwise_model.vllm_model.model.layers[layer_id]
        attn_layer = layer.self_attn
        q, k = attn_layer.rotary_emb(all_positions, q, k)

        lst_q = 0
        lst_kv = 0
        all_top_indices_list = []

        for req_idx in range(self.batch_size):
            start_idx_q = start_locs_q[req_idx]
            end_idx_q = start_locs_q[req_idx + 1]
            start_idx_kv = start_locs_kv[req_idx]
            end_idx_kv = start_locs_kv[req_idx + 1]
                        
            q_req = q[start_idx_q:end_idx_q]
            k_req = k[start_idx_q:end_idx_q]
            v_req = v[start_idx_q:end_idx_q]
            residual_req = residual[start_idx_q:end_idx_q]
            attn_output_req = attn_output[start_idx_q:end_idx_q]
            q_len = end_idx_q - start_idx_q

            old_k_req = old_k[start_idx_kv:end_idx_kv]
            old_v_req = old_v[start_idx_kv:end_idx_kv]
            kv_len = end_idx_kv - start_idx_kv

            if layer_id in self.common_metadata.check_layers:
                if k_req.shape[0] != old_k_req.shape[0]:
                    print(f"[WARNING] Mismatched shapes for request {req_idx} at layer {layer_id}: k_req.shape={k_req.shape}, old_k_req.shape={old_k_req.shape}")
                    assert k_req.shape[0] > old_k_req.shape[0]
                    k_req = k_req[:old_k_req.shape[0]]

                top_indices = self.token_selection_policy.select_recompute_tokens(
                    k_new=k_req, k_old=old_k_req,
                    layer_id=layer_id,
                    recomp_ratio=self.common_metadata.recomp_ratios[0],
                    metadata=self.batch_metadata[req_idx],
                )
                topk_num = len(top_indices)
                
                q_req = q_req[top_indices]
                k_req = k_req[top_indices]
                v_req = v_req[top_indices]
                residual_req = residual_req[top_indices]

                self.batch_metadata[req_idx].imp_indices = top_indices
                self.batch_metadata[req_idx].positions = self.batch_metadata[req_idx].positions[top_indices]
                # attn_output_req = attn_output_req[:topk_num].clone()

                all_top_indices_list.append(top_indices)
                
                global_indices = start_idx_kv + top_indices
                old_k[global_indices] = k_req
                old_v[global_indices] = v_req
                
                kv_len = end_idx_kv - start_idx_kv
                q[lst_q:lst_q + topk_num] = q_req
                old_k[lst_kv:lst_kv + kv_len] = old_k[start_idx_kv:end_idx_kv]
                old_v[lst_kv:lst_kv + kv_len] = old_v[start_idx_kv:end_idx_kv]
                residual[lst_q:lst_q + topk_num] = residual_req
                # attn_output[lst_q:lst_q + topk_num] = attn_output_req

                lst_q += topk_num
                lst_kv += kv_len
            else:
                
                if self.batch_metadata[req_idx].imp_indices is not None:
                    global_indices = start_idx_kv + self.batch_metadata[req_idx].imp_indices
                    old_k[global_indices] = k_req
                    old_v[global_indices] = v_req
                    
                    old_k[lst_kv:lst_kv + kv_len] = old_k[start_idx_kv:end_idx_kv]
                    old_v[lst_kv:lst_kv + kv_len] = old_v[start_idx_kv:end_idx_kv]
                
                assert lst_q == start_idx_q and (lst_q + q_len) == end_idx_q
                # residual[lst_q:lst_q + q_len] = residual_req
                # attn_output[lst_q:lst_q + q_len] = attn_output_req

                lst_q += q_len
                lst_kv += kv_len
        
        if layer_id in self.common_metadata.check_layers:
            attn_metadata.update_from_top_indices(all_top_indices_list)

        return q[:lst_q], old_k[:lst_kv], old_v[:lst_kv], residual[:lst_q], attn_output[:lst_q], attn_metadata

    def batch_blend_layer(
        self,
        all_tokens: list[torch.Tensor],
        all_token_masks: list[Optional[torch.Tensor]],
        kvcaches: list,
        all_slot_mappings: list[torch.Tensor],
    ):
        batch_layerwise_model_executor = self.layerwise_model.batch_compute_layer(all_tokens)
        batch_layerwise_retriever = self.cache_engine.batch_retrieve_layer(
            all_tokens,
            all_token_masks,
            kvcaches,
            all_slot_mappings,
        )
        next(batch_layerwise_retriever)
        yield

        for i in range(self.num_layers):
            next(batch_layerwise_retriever)
            next(batch_layerwise_model_executor)

            # NC for recomp: post-layer hook for early-stop tracking (batch)
            for metadata in self.batch_metadata:
                self.token_selection_policy.update_after_layer(
                    layer_id=i, metadata=metadata
                )

            yield
        next(batch_layerwise_retriever)
        
        for metadata in self.batch_metadata:
            metadata.clean()
        
        yield
    
    def batch_blend(
        self,
        all_tokens: list[torch.Tensor],
        all_token_masks: list[Optional[torch.Tensor]],
        kvcaches: list,
        all_slot_mappings: list[torch.Tensor],
    ):
        """
        Perform batch blending for multiple token sequences.
        """
        # CUDA event timing for precise GPU work measurement
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()

        batch_layerwise_blender = self.batch_blend_layer(all_tokens, all_token_masks, kvcaches, all_slot_mappings)

        for i in range(self.num_layers + 2):
            next(batch_layerwise_blender)

        end_event.record()
        end_event.synchronize()
        self._batch_blend_gpu_time_s = start_event.elapsed_time(end_event) / 1000.0

    def init_batch_info(self, batch_size: int):
        self.batch_metadata = [
            LMCBlendMetadata(
                imp_indices=None,
                attn_mask=None,
                positions=None,
            )
            for _ in range(batch_size)
        ]
        self.batch_size = batch_size

    # NC for recomp: Query context for FusionRAG-QG policy ─────────────────────────
    def set_query_context(
        self,
        query_token_ids: Optional[torch.Tensor] = None,
    ):
        """Set query-token embeddings for FusionRAG-QG (single request).

        Call this **before** ``blend()`` when using FusionRAG-QG policy.
        If *query_token_ids* is ``None`` or empty, query context is
        cleared and the policy will fall back to diff_k scoring.
        """
        if query_token_ids is not None and len(query_token_ids) > 0:
            with torch.no_grad():
                self.metadata.query_hidden_states = (
                    self.layerwise_model.vllm_model.get_input_embeddings(
                        query_token_ids.to(self.device)
                    )
                )
        else:
            self.metadata.query_hidden_states = None

    def set_batch_query_context(
        self,
        all_query_token_ids: Optional[list] = None,
    ):
        """Set query-token embeddings for FusionRAG-QG (batch).

        Call this **after** ``init_batch_info()`` and **before**
        ``batch_blend()``.  Each element may be ``None`` if no query
        context is available for that request.
        """
        if all_query_token_ids is None:
            return
        for req_idx, query_ids in enumerate(all_query_token_ids):
            if (
                req_idx < len(self.batch_metadata)
                and query_ids is not None
                and len(query_ids) > 0
            ):
                with torch.no_grad():
                    self.batch_metadata[req_idx].query_hidden_states = (
                        self.layerwise_model.vllm_model.get_input_embeddings(
                            query_ids.to(self.device)
                        )
                    )
    ################

    def reset_profiling_stats(self):
        """重置流水线性能统计数据"""
        self.profiling_stats = {
            "retrieve_times": [],  # 初始retrieve时间
            "layer_retrieve_times": [],  # 每层的retrieve时间
            "layer_compute_times": [],  # 每层的compute时间
            "layer_total_times": [],  # 每层的总时间（串行）
            "layer_overlap_times": [],  # 每层的重叠时间（并行）
            "total_layer_times": [],  
        }

    def get_pipeline_coverage_stats(self):
        """
        计算流水线覆盖效果统计
        返回：
        - total_serial_time: 串行执行的总时间
        - total_parallel_time: 流水线并行的总时间
        - coverage_ratio: 流水线覆盖率 (节省的时间 / 串行总时间)
        - avg_layer_stats: 平均每层的统计信息
        """

        # 计算平均每层的统计
        num_layers = len(self.profiling_stats["layer_retrieve_times"])
        avg_retrieve = sum(self.profiling_stats["layer_retrieve_times"]) / len(self.profiling_stats["layer_retrieve_times"]) if len(self.profiling_stats["layer_retrieve_times"]) > 0 else 0
        avg_compute = sum(self.profiling_stats["layer_compute_times"]) / len(self.profiling_stats["layer_compute_times"]) if len(self.profiling_stats["layer_compute_times"]) > 0 else 0
        avg_total = sum(self.profiling_stats["total_layer_times"]) / len(self.profiling_stats["total_layer_times"]) if len(self.profiling_stats["total_layer_times"]) > 0 else 0

        stats = {
            "num_layers": num_layers,
            "avg_layer_retrieve_ms": avg_retrieve * 1000,
            "avg_layer_compute_ms": avg_compute * 1000,
            "avg_total_layer_ms": avg_total * 1000,
        }

        return stats

    def print_pipeline_coverage_stats(self):
        """打印流水线覆盖效果统计"""
        stats = self.get_pipeline_coverage_stats()
        if stats is None:
            logger.info("Pipeline profiling is not enabled or no data collected.")
            return

        logger.info("=" * 60)
        logger.info("Average per layer:")
        logger.info(f"  Retrieve time: {stats['avg_layer_retrieve_ms']:.4f} ms")
        logger.info(f"  Compute time: {stats['avg_layer_compute_ms']:.4f} ms")
        logger.info(f"  Total time: {stats['avg_total_layer_ms']:.4f} ms")
        logger.info("=" * 60)

    def process_qkv(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        residual: torch.Tensor,
        layer_id: int,
        attn_output: Optional[torch.Tensor],
        attn_metadata: LMCAttnMetadata,
    ):
        logger.debug(f"Blender is processing KV for layer {layer_id}")
        old_k, old_v = self.gpu_connector.get_kv(layer_id)

        if attn_output is None:
            attn_output = torch.empty(
                q.shape,
                dtype=q.dtype,
                device=q.device,
            )

        # perform positional encoding
        if self.metadata.positions is None:
            self.metadata.positions = torch.arange(
                q.shape[0], device=q.device, dtype=torch.int64
            )
        layer = self.layerwise_model.vllm_model.model.layers[layer_id]
        attn_layer = layer.self_attn
        q, k = attn_layer.rotary_emb(self.metadata.positions, q, k)

        if layer_id in self.common_metadata.check_layers:
            if k.shape[0] != old_k.shape[0]:
                print(f"[WARNING] Mismatched shapes at layer {layer_id}: k.shape={k.shape}, old_k.shape={old_k.shape}")
                assert k.shape[0] > old_k.shape[0]
                k = k[:old_k.shape[0]]

            assert self.common_metadata.recomp_ratios is not None

            # NC for recomp
            top_indices = self.token_selection_policy.select_recompute_tokens(
                k_new=k, k_old=old_k,
                layer_id=layer_id,
                recomp_ratio=self.common_metadata.recomp_ratios[0],
                metadata=self.metadata,
            )
            topk_num = len(top_indices)
            ############

            k, v = k[top_indices], v[top_indices]
            q = q[top_indices]
            residual = residual[top_indices]

            logger.debug(f"Number of indices picked: {len(top_indices)}")

            self.metadata.imp_indices = top_indices
            self.metadata.positions = self.metadata.positions[top_indices]
            attn_output = attn_output[:topk_num]

            attn_metadata.update_from_top_indices(top_indices)

        if self.metadata.imp_indices is not None:
            old_k[self.metadata.imp_indices] = k
            old_v[self.metadata.imp_indices] = v
            return q, old_k, old_v, residual, attn_output, attn_metadata
        else:
            return q, k, v, residual, attn_output, attn_metadata

    # NOTE(Jiayi): Exposing this `blend_layer` interface as we might
    # want to ochestrate the blending process elsewhere
    def blend_layer(
        self,
        tokens: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        """
        Perform layerwiese retrieve + blending.
        """

        # TODO(Jiayi): store is currently not included in this function

        # self.metadata.instrumentation = RecomputeInstrumentation(
        #     policy_name=self.token_selection_policy.name,
        # )

        layerwise_model_executor = self.layerwise_model.compute_layer(tokens)
        layerwise_retriever = self.cache_engine.retrieve_layer(tokens, mask, **kwargs)

        next(layerwise_retriever)
        yield

        for i in range(self.num_layers):
            next(layerwise_retriever)
            next(layerwise_model_executor)

            # NC for recomp: post-layer hook for early-stop tracking
            self.token_selection_policy.update_after_layer(
                layer_id=i, metadata=self.metadata
            )

            yield
        next(layerwise_retriever)

        self.metadata.clean()
        yield

    def blend(
        self,
        tokens: Union[torch.Tensor, list[int]],
        mask: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        """
        Perform blending for the given tokens.
        """

        t0 = time.perf_counter()
        if isinstance(tokens, list):
            tokens = torch.tensor(tokens).to(self.device)

        layerwise_blender = self.blend_layer(tokens, mask, **kwargs)

        for i in range(self.num_layers + 2):
            next(layerwise_blender)

        t1 = time.perf_counter()
        print(f"[Blending completed] in {(t1 - t0) * 1000:.4f} ms")
