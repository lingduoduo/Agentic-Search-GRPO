"""Background-task bookkeeping for fire-and-forget evaluation runs."""

from __future__ import annotations

import asyncio


# `asyncio` holds only weak references to running tasks, so a fire-and-forget
# background eval could be garbage-collected mid-flight -- silently, since the
# log line it writes on completion is the route's only observable output. Hold
# a strong reference for the task's lifetime and drop it when it finishes.
_background_tasks: set[asyncio.Task] = set()


def _run_detached(coro) -> asyncio.Task:
    task = asyncio.ensure_future(coro)
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)
    return task
