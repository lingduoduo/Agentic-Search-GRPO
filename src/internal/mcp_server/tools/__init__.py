"""Tool registrations for the Agentic Search MCP server."""

# Import tool modules so decorators execute when the package is imported.
from src.internal.mcp_server.tools import chat  # noqa: F401
from src.internal.mcp_server.tools import documents  # noqa: F401
from src.internal.mcp_server.tools import research  # noqa: F401
from src.internal.mcp_server.tools import search  # noqa: F401
