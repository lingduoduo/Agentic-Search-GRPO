"""The shared FastMCP server instance that the MCP tool and resource handlers
register on, and that ``src.app.http.mcp_app`` serves."""

from fastmcp import FastMCP

from src.internal.service.mcp.auth import AgenticSearchTokenVerifier


mcp_server = FastMCP(
    name="Agentic Search MCP Server",
    version="1.0.0",
    auth=AgenticSearchTokenVerifier(),
)
