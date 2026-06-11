# SPDX-License-Identifier: Apache-2.0
# Standard
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

# Third Party
import torch


@dataclass
class LMCBlendCommonMetadata:
    """
    CommonMetadata (fixed hyperparams) for blending operations in LMCache.
    """

    check_layers: List[int]
    recomp_ratios: Optional[List[float]] = None
    thresholds: Optional[List[float]] = None


@dataclass
class LMCBlendMetadata:
    """
    Metadata (determined during runtime) for blending operations in LMCache.
    """

    imp_indices: Optional[torch.Tensor] = None
    attn_mask: Optional[torch.Tensor] = None
    positions: Optional[torch.Tensor] = None

    def clean(self):
        self.imp_indices = None
        self.attn_mask = None
        self.positions = None










@dataclass
class CraftChunkMetadata:
    cci: float = None
    variant_id: Optional[str] = None



@dataclass
class RecompMetadata:
    check_layers: List[int]
    recomp_ratios: Optional[List[float]] = None
    thresholds: Optional[List[float]] = None

@dataclass
class BlendRunningMetadata(RecompMetadata):
    pass

@dataclass
class CraftRunningMetadata(RecompMetadata):
    def __init__(self, chunk_meta):
        super().__init__()
        
        
@dataclass
class BlendRunningMetadata(RecompMetadata):
    pass

class RequestMetadataManager:
    """Manager for per-request metadata, including recomputation metadata and
    instrumentation.

    This is a thin wrapper around the BlendMetadata dataclass, providing
    some helper methods for updating and cleaning metadata.
    """

    def __init__(self, config):
        self.req_metadata = dict()  # request_id → BlendMetadata
        self.recomp_strategy = config.recomp_strategy
    
    def add_request(self, request_id: str, chunk_meta):
        if request_id in self.req_metadata:
            return  # already exists

        if self.recomp_strategy == "blend":
            self.req_metadata[request_id] = BlendRunningMetadata()
        elif self.recomp_strategy == "craft":
            self.req_metadata[request_id] = CraftRunningMetadata(chunk_meta=chunk_meta)
        elif self.recomp_strategy == "fusionrag":
            self.req_metadata[request_id] = FusionRunningMetadata()
        else:
            raise ValueError(f"Unsupported recomputation type: {self.recomp_strategy}")

    def get_metadata(self, request_id: str):
        return self.req_metadata[request_id]
    
    def remove_request(self, request_id: str):
        if request_id in self.req_metadata:
            self.req_metadata[request_id].clean()
            del self.req_metadata[request_id]