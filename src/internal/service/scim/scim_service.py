"""SCIM resource to stored-user field mapping and group-member validation.

Used by the SCIM 2.0 route handlers in src/internal/handler/scim_handler.py.
"""

from __future__ import annotations

import uuid

from src.internal.schema.scim_schema import ScimGroupMember
from src.internal.schema.scim_schema import ScimMappingFields
from src.internal.schema.scim_schema import ScimUserResource
from src.internal.service.scim.dal import ScimDAL
from src.internal.service.scim.providers.base import serialize_emails


def _mapping_to_fields(mapping: dict | None) -> ScimMappingFields | None:
    if not mapping:
        return None
    return ScimMappingFields(
        department=mapping.get("department"),
        manager=mapping.get("manager"),
        given_name=mapping.get("given_name"),
        family_name=mapping.get("family_name"),
        scim_emails_json=mapping.get("scim_emails_json"),
    )


def _fields_from_resource(resource: ScimUserResource) -> ScimMappingFields:
    ext = resource.enterprise_extension
    department = ext.department if ext else None
    manager = ext.manager.value if ext and ext.manager else None
    return ScimMappingFields(
        department=department,
        manager=manager,
        given_name=resource.name.givenName if resource.name else None,
        family_name=resource.name.familyName if resource.name else None,
        scim_emails_json=serialize_emails(resource.emails),
    )


def _scim_name_str(resource: ScimUserResource) -> str | None:
    name = resource.name
    if not name:
        return None
    if name.formatted:
        return name.formatted
    parts = " ".join(p for p in [name.givenName, name.familyName] if p)
    return parts or None


def _is_valid_uuid(value: str) -> bool:
    try:
        uuid.UUID(value)
        return True
    except ValueError:
        return False


def _parse_members(
    members: list[ScimGroupMember], dal: ScimDAL
) -> tuple[list[str], str | None]:
    uuids: list[str] = []
    for m in members:
        if not _is_valid_uuid(m.value):
            return [], f"Invalid member ID: {m.value}"
        uuids.append(m.value)
    if uuids:
        missing = dal.validate_member_ids(uuids)
        if missing:
            return [], f"Member(s) not found: {', '.join(missing)}"
    return uuids, None
