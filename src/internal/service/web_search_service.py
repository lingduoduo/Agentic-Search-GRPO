"""In-memory web-search provider store behind the admin router."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field

from fastapi import HTTPException

from src.internal.schema.web_search_schema import WebContentProviderConfig
from src.internal.schema.web_search_schema import WebContentProviderType
from src.internal.schema.web_search_schema import WebContentProviderUpsertRequest
from src.internal.schema.web_search_schema import WebContentProviderView
from src.internal.schema.web_search_schema import WebSearchProviderConfig
from src.internal.schema.web_search_schema import WebSearchProviderType
from src.internal.schema.web_search_schema import WebSearchProviderUpsertRequest
from src.internal.schema.web_search_schema import WebSearchProviderView


@dataclass
class _StoredSearchProvider:
    id: int
    name: str
    provider_type: WebSearchProviderType
    config: WebSearchProviderConfig = field(default_factory=WebSearchProviderConfig)
    api_key: str | None = None
    is_active: bool = False


@dataclass
class _StoredContentProvider:
    id: int
    name: str
    provider_type: WebContentProviderType
    config: WebContentProviderConfig = field(default_factory=WebContentProviderConfig)
    api_key: str | None = None
    is_active: bool = False


class WebSearchProviderStore:
    """Tiny in-memory store used by the FastAPI admin router."""

    def __init__(self) -> None:
        self._next_id = 1
        self._search_providers: dict[int, _StoredSearchProvider] = {}
        self._content_providers: dict[int, _StoredContentProvider] = {}

    def list_search_providers(self) -> list[WebSearchProviderView]:
        return [
            _search_view(provider)
            for provider in sorted(self._search_providers.values(), key=lambda p: p.id)
        ]

    def upsert_search_provider(
        self, request: WebSearchProviderUpsertRequest
    ) -> WebSearchProviderView:
        self._ensure_unique_search_name(request.name, request.id)

        provider_id = request.id or self._allocate_id()
        self._next_id = max(self._next_id, provider_id + 1)
        existing = self._search_providers.get(provider_id)
        api_key = existing.api_key if existing else None
        if request.api_key_changed or request.api_key is not None:
            api_key = request.api_key

        provider = _StoredSearchProvider(
            id=provider_id,
            name=request.name.strip(),
            provider_type=request.provider_type,
            config=request.config,
            api_key=api_key,
            is_active=existing.is_active if existing else False,
        )
        self._search_providers[provider_id] = provider
        if request.activate:
            self.activate_search_provider(provider_id)
        return _search_view(self._search_providers[provider_id])

    def delete_search_provider(self, provider_id: int) -> None:
        if self._search_providers.pop(provider_id, None) is None:
            raise HTTPException(status_code=404, detail="Search provider not found.")

    def activate_search_provider(self, provider_id: int) -> WebSearchProviderView:
        provider = self._get_search_provider(provider_id)
        for stored in self._search_providers.values():
            stored.is_active = stored.id == provider.id
        return _search_view(provider)

    def deactivate_search_provider(self, provider_id: int) -> None:
        self._get_search_provider(provider_id).is_active = False

    def get_search_provider_by_type(
        self, provider_type: WebSearchProviderType
    ) -> _StoredSearchProvider | None:
        active = [
            provider
            for provider in self._search_providers.values()
            if provider.provider_type == provider_type and provider.is_active
        ]
        if active:
            return active[0]
        return next(
            (
                provider
                for provider in self._search_providers.values()
                if provider.provider_type == provider_type
            ),
            None,
        )

    def list_content_providers(self) -> list[WebContentProviderView]:
        return [
            _content_view(provider)
            for provider in sorted(self._content_providers.values(), key=lambda p: p.id)
        ]

    def upsert_content_provider(
        self, request: WebContentProviderUpsertRequest
    ) -> WebContentProviderView:
        self._ensure_unique_content_name(request.name, request.id)

        provider_id = request.id or self._allocate_id()
        self._next_id = max(self._next_id, provider_id + 1)
        existing = self._content_providers.get(provider_id)
        api_key = existing.api_key if existing else None
        if request.api_key_changed or request.api_key is not None:
            api_key = request.api_key

        provider = _StoredContentProvider(
            id=provider_id,
            name=request.name.strip(),
            provider_type=request.provider_type,
            config=request.config,
            api_key=api_key,
            is_active=existing.is_active if existing else False,
        )
        self._content_providers[provider_id] = provider
        if request.activate:
            self.activate_content_provider(provider_id)
        return _content_view(self._content_providers[provider_id])

    def delete_content_provider(self, provider_id: int) -> None:
        if self._content_providers.pop(provider_id, None) is None:
            raise HTTPException(status_code=404, detail="Content provider not found.")

    def activate_content_provider(self, provider_id: int) -> WebContentProviderView:
        provider = self._get_content_provider(provider_id)
        for stored in self._content_providers.values():
            stored.is_active = stored.id == provider.id
        return _content_view(provider)

    def deactivate_content_provider(self, provider_id: int) -> None:
        self._get_content_provider(provider_id).is_active = False

    def reset_content_provider_default(self) -> None:
        for provider in self._content_providers.values():
            provider.is_active = False

    def get_content_provider_by_type(
        self, provider_type: WebContentProviderType
    ) -> _StoredContentProvider | None:
        active = [
            provider
            for provider in self._content_providers.values()
            if provider.provider_type == provider_type and provider.is_active
        ]
        if active:
            return active[0]
        return next(
            (
                provider
                for provider in self._content_providers.values()
                if provider.provider_type == provider_type
            ),
            None,
        )

    def _allocate_id(self) -> int:
        provider_id = self._next_id
        self._next_id += 1
        return provider_id

    def _get_search_provider(self, provider_id: int) -> _StoredSearchProvider:
        provider = self._search_providers.get(provider_id)
        if provider is None:
            raise HTTPException(status_code=404, detail="Search provider not found.")
        return provider

    def _get_content_provider(self, provider_id: int) -> _StoredContentProvider:
        provider = self._content_providers.get(provider_id)
        if provider is None:
            raise HTTPException(status_code=404, detail="Content provider not found.")
        return provider

    def _ensure_unique_search_name(self, name: str, provider_id: int | None) -> None:
        normalized = name.strip().lower()
        for existing in self._search_providers.values():
            if existing.name.lower() == normalized and existing.id != provider_id:
                raise HTTPException(
                    status_code=400,
                    detail=f"A search provider named '{name}' already exists.",
                )

    def _ensure_unique_content_name(self, name: str, provider_id: int | None) -> None:
        normalized = name.strip().lower()
        for existing in self._content_providers.values():
            if existing.name.lower() == normalized and existing.id != provider_id:
                raise HTTPException(
                    status_code=400,
                    detail=f"A content provider named '{name}' already exists.",
                )


def _search_view(provider: _StoredSearchProvider) -> WebSearchProviderView:
    return WebSearchProviderView(
        id=provider.id,
        name=provider.name,
        provider_type=provider.provider_type,
        is_active=provider.is_active,
        config=provider.config,
        masked_api_key=_mask_api_key(provider.api_key),
    )


def _content_view(provider: _StoredContentProvider) -> WebContentProviderView:
    return WebContentProviderView(
        id=provider.id,
        name=provider.name,
        provider_type=provider.provider_type,
        is_active=provider.is_active,
        config=provider.config,
        masked_api_key=_mask_api_key(provider.api_key),
    )


def _mask_api_key(api_key: str | None) -> str | None:
    if not api_key:
        return None
    if len(api_key) <= 8:
        return f"{api_key[:2]}...{api_key[-1:]}"
    return f"{api_key[:4]}...{api_key[-4:]}"
