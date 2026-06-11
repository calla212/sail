# SPDX-License-Identifier: Apache-2.0
# Standard
from typing import Optional

# Third Party
from fastapi import APIRouter
from starlette.requests import Request
from starlette.responses import PlainTextResponse

router = APIRouter()


@router.get("/hot_cache_read_only")
async def set_or_get_hot_cache_read_only(
    request: Request,
    enabled: Optional[bool] = None,
):
    adapter = request.app.state.lmcache_adapter

    if enabled is None:
        current = adapter.get_local_cpu_hot_cache_read_only()
        if current is None:
            return PlainTextResponse(
                content="hot_cache_read_only is only available on worker side",
                status_code=400,
            )
        return PlainTextResponse(
            content=f"local_cpu_hot_cache_read_only={current}",
            media_type="text/plain",
        )

    updated = adapter.set_local_cpu_hot_cache_read_only(enabled)
    if not updated:
        return PlainTextResponse(
            content="failed to update hot_cache_read_only",
            status_code=400,
        )

    return PlainTextResponse(
        content=f"set local_cpu_hot_cache_read_only={enabled}",
        media_type="text/plain",
    )
