# ChunkCache Runtime

ChunkCache Runtime is a source snapshot of a vLLM-based serving runtime with
ChunkCache scheduling changes and LMCache integration code.

## What Is Included

- `src/vllm/`: vLLM runtime fork.
- `src/vllm/v1/core/sched/`: ChunkCache scheduler and cost-model code.
- `src/lmcache/`: LMCache integration and storage code.

This repository does not include experiment logs, paper files, Python caches, or
compiled native extension binaries.

## Install

```bash
python -m pip install -U pip
python -m pip install -e .
```

Some runtime paths require native vLLM or LMCache extensions. Build those
extensions according to the matching upstream requirements before using the full
GPU serving stack.

## Quick Check

```bash
python -m py_compile src/vllm/v1/core/sched/cost_model.py src/vllm/v1/core/sched/scheduler.py
python -m compileall src/vllm/v1/core/sched
```

## License

This source snapshot follows the Apache-2.0 license. See `LICENSE` and `NOTICE`.
