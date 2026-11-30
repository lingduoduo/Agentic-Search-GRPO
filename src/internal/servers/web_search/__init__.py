"""Web-search provider administration API."""

from src.internal.servers.web_search.api import WebSearchProviderStore
from src.internal.servers.web_search.api import create_admin_router
from src.internal.servers.web_search.api import create_app

__all__ = ["WebSearchProviderStore", "create_admin_router", "create_app"]
