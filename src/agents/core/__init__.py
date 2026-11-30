"""Framework primitives shared by every agent loop.

These modules are *not* agent loops — they are the base class, the state
dataclasses, and the control-flow tracing that the
``generation``/``search``/``tool`` loop packages are built from.
"""

from src.agents.core.base import AgentLoopBase as AgentLoopBase
from src.agents.core.base import AgentLoopConfig as AgentLoopConfig
from src.agents.core.base import AgentLoopOutput as AgentLoopOutput
from src.agents.core.base import OnTurnCallback as OnTurnCallback
from src.agents.core.base import RolloutStep as RolloutStep
from src.agents.core.base import register as register
from src.agents.core.base import simple_timer as simple_timer
from src.agents.core.control_flow_trace import ControlFlowEvent as ControlFlowEvent
from src.agents.core.control_flow_trace import (
    ControlFlowRecorder as ControlFlowRecorder,
)
from src.agents.core.control_flow_trace import EventSink as EventSink
from src.agents.core.state import AgentState as AgentState
from src.agents.core.state import PerformanceMetrics as PerformanceMetrics
from src.agents.core.state import TaskStatus as TaskStatus
from src.agents.core.state import ToolExecutionResult as ToolExecutionResult
from src.agents.core.state import UserRequest as UserRequest
