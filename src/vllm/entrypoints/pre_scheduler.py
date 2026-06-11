import os
from sre_compile import isstring
import time
import token
import torch
from typing import Union, List

def _hash_tokens(tokens: Union[torch.Tensor, List[int]]) -> int: # TODO: 与lmcache对齐，支持其他hash算法
    if isinstance(tokens, torch.Tensor):
        tokens_tuple = tuple(tokens.cpu().tolist())
    elif isinstance(tokens, list):
        tokens_tuple = tuple(tokens)
    else:
        raise ValueError(f"Unsupported tokens type: {type(tokens)}")
    return hash((None, tokens_tuple, None))

def schedule_requests_with_lmcache(request_batch: list, tokenizer) -> list:
    print(f"Scheduling requests with LMCache, batch size = {len(request_batch)}", flush=True)
    t0 = time.perf_counter()
    request_batch, prompt_token_ids = _greedy_reorder_chunk(requests = request_batch, tokenizer = tokenizer, batch_num = 10)
    print(f"Scheduling done in {time.perf_counter() - t0:.2f} seconds", flush=True)
    return request_batch, prompt_token_ids

def _split_prompt_token_ids(tokens: list[int]) -> list[list[int]]:
    spec_tokens = os.environ.get('SPECIAL_TOKENS', ' # # ')
    assert spec_tokens == " # # "
    
    segments: list[list[int]] = []
    current: list[int] = []
    i = 0
    n = len(tokens)
    while i < n:
        if tokens[i] == 674 and i + 1 < n and tokens[i + 1] == 674:
            segments.append(current)
            current = []
            i += 2
        else:
            current.append(tokens[i])
            i += 1
    
    if len(current) > 1 and current[0] != 220:
        segments.append(current)
    return segments

def _greedy_reorder_chunk(requests, tokenizer, batch_num) -> list[dict]:
    # TODO: 完善priority的支持？
    def get_segments(req) -> list[list[int]]:
        prompt = req.get('prompt')
        if isinstance(prompt, str):
            req["prompt_token_ids"] = tokenizer.encode(prompt)
            token_list = req["prompt_token_ids"]
        else:
            assert isinstance(prompt, dict) and 'prompt_token_ids' in prompt
            token_list = prompt['prompt_token_ids']
        return _split_prompt_token_ids(token_list)

    def equal_seg_count(a_segs: list, b_segs: list) -> int:
        cnt = 0
        for a in a_segs:
            for b in b_segs:
                if a == b:
                    cnt += 1
        return cnt

    req_num = len(requests)
    segs = [get_segments(r) for r in requests]
    hashed_segs = []
    for seg_list in segs:
        hashed_seg = []
        for seg in seg_list:
            hashed_seg.append(_hash_tokens(seg))
        hashed_segs.append(hashed_seg)

    dist: list[list[int]] = [[0] * req_num for _ in range(req_num)]
    for i in range(req_num):
        for j in range(i + 1, req_num):
            v = equal_seg_count(hashed_segs[i], hashed_segs[j])
            dist[i][j] = v
            dist[j][i] = v

    origin_idx = max(
        range(req_num),
        key=lambda i: (
            sum(dist[i][j] for j in range(req_num) if j != i),
            -requests[i].get('priority', 0),
        ),
    )
    ordered_indices: list[int] = [origin_idx]
    remaining: set[int] = set(range(req_num))
    remaining.remove(origin_idx)
    window_size = max(1, int(batch_num))

    while remaining:
        window = ordered_indices[-window_size:]
        best_idx = None
        best_key = None
        
        for j in remaining:
            sim_sum = 0
            for k in window:
                sim_sum += dist[j][k]
            key = (-sim_sum, requests[j].get('priority', 0))
            if best_idx is None or key < best_key:
                best_idx = j
                best_key = key
        
        ordered_indices.append(best_idx)
        remaining.remove(best_idx)
    return [requests[i] for i in ordered_indices], [hashed_segs[i] for i in ordered_indices]
