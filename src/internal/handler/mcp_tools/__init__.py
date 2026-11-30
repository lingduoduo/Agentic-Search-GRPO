"""Tool registrations for the Agentic Search MCP server."""

# Import tool modules so decorators execute when the package is imported.
from src.internal.handler.mcp_tools import chat  # noqa: F401
from src.internal.handler.mcp_tools import documents  # noqa: F401
from src.internal.handler.mcp_tools import research  # noqa: F401
from src.internal.handler.mcp_tools import search  # noqa: F401
