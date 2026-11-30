"""External hook execution helpers."""

from src.internal.service.hooks.executor import HookConfig
from src.internal.service.hooks.executor import HookExecutionError
from src.internal.service.hooks.executor import HookExecutionRecord
from src.internal.service.hooks.executor import HookFailStrategy
from src.internal.service.hooks.executor import HookPoint
from src.internal.service.hooks.executor import HookRegistry
from src.internal.service.hooks.executor import HookSkipped
from src.internal.service.hooks.executor import HookSoftFailed
from src.internal.service.hooks.executor import execute_hook

__all__ = [
    "HookConfig",
    "HookExecutionError",
    "HookExecutionRecord",
    "HookFailStrategy",
    "HookPoint",
    "HookRegistry",
    "HookSkipped",
    "HookSoftFailed",
    "execute_hook",
]
