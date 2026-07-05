from .duplicate_detector import (
    check_duplicate,
    register_document,
    list_registered_documents,
    clear_registry,
    DuplicateCheckResult,
)

__all__ = [
    "check_duplicate",
    "register_document",
    "list_registered_documents",
    "clear_registry",
    "DuplicateCheckResult",
]
