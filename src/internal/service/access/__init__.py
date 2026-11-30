"""Access-control helpers for Agentic Search."""

from src.internal.service.access.access import PUBLIC_ACL
from src.internal.service.access.access import acl_for_document_access
from src.internal.service.access.access import acl_for_store_user
from src.internal.service.access.access import acl_for_user
from src.internal.service.access.access import can_access_acl
from src.internal.service.access.access import can_access_document
from src.internal.service.access.access import metadata_with_acl
from src.internal.service.access.access import prefix_email
from src.internal.service.access.access import prefix_external_group
from src.internal.service.access.access import prefix_group
from src.internal.service.access.access import prefix_user
from src.internal.service.access.hierarchy_access import inherited_group_ids
from src.internal.service.access.hierarchy_access import merge_document_access

__all__ = [
    "PUBLIC_ACL",
    "acl_for_document_access",
    "acl_for_store_user",
    "acl_for_user",
    "can_access_acl",
    "can_access_document",
    "inherited_group_ids",
    "merge_document_access",
    "metadata_with_acl",
    "prefix_email",
    "prefix_external_group",
    "prefix_group",
    "prefix_user",
]
