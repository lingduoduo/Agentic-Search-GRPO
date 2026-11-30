"""Tool loop: generic function-calling agent."""

from src.agents.tool.tool_calling import ApprovalDecision as ApprovalDecision
from src.agents.tool.tool_calling import EscalationDecision as EscalationDecision
from src.agents.tool.tool_calling import ToolAgentLoop as ToolAgentLoop
from src.agents.tool.tool_calling import ToolAgentLoopConfig as ToolAgentLoopConfig
from src.agents.tool.tool_calling import ToolApprovalCallback as ToolApprovalCallback
from src.agents.tool.tool_calling import ToolApprovalRequest as ToolApprovalRequest
from src.agents.tool.tool_calling import (
    ToolEscalationCallback as ToolEscalationCallback,
)
from src.agents.tool.tool_calling import ToolEscalationRequest as ToolEscalationRequest
