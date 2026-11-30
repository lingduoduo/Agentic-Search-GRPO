"""Framework primitives shared by every agent loop.

These modules are *not* agent loops — they are the base class, the state
dataclasses, and the control-flow tracing that the
``generation``/``search``/``tool`` loop packages are built from.
"""

from src.internal.core.agent.core.base import AgentLoopBase as AgentLoopBase
from src.internal.core.agent.core.base import AgentLoopConfig as AgentLoopConfig
from src.internal.core.agent.core.base import AgentLoopOutput as AgentLoopOutput
from src.internal.core.agent.core.base import OnTurnCallback as OnTurnCallback
from src.internal.core.agent.core.base import RolloutStep as RolloutStep
from src.internal.core.agent.core.base import register as register
from src.internal.core.agent.core.base import simple_timer as simple_timer
from src.internal.core.agent.core.control_flow_trace import (
    ControlFlowEvent as ControlFlowEvent,
)
from src.internal.core.agent.core.control_flow_trace import (
    ControlFlowRecorder as ControlFlowRecorder,
)
from src.internal.core.agent.core.control_flow_trace import EventSink as EventSink
from src.internal.core.agent.core.state import AgentState as AgentState
from src.internal.core.agent.core.state import PerformanceMetrics as PerformanceMetrics
from src.internal.core.agent.core.state import TaskStatus as TaskStatus
from src.internal.core.agent.core.state import (
    ToolExecutionResult as ToolExecutionResult,
)
from src.internal.core.agent.core.state import UserRequest as UserRequest
