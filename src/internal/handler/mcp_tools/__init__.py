"""Tool registrations for the Agentic Search MCP server."""

# Import tool modules so decorators execute when the package is imported, so
# importing any one tool module registers every tool (and the resources, which
# mcp_app registers first).
from src.internal.handler import mcp_resources  # noqa: F401
from src.internal.handler.mcp_tools import chat  # noqa: F401
from src.internal.handler.mcp_tools import documents  # noqa: F401
from src.internal.handler.mcp_tools import research  # noqa: F401
from src.internal.handler.mcp_tools import search  # noqa: F401
from src.internal.handler.mcp_tools import dynamic  # noqa: F401
from src.internal.handler.mcp_tools import memory  # noqa: F401
