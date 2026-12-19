"""Document type definitions."""

from __future__ import annotations

from typing import Any, Dict


class DocumentType(str):
    """A document type identifier (string subclass for easy comparison)."""

    INVENTORY = "inventory"

    def __new__(cls, value="inventory", *args, **kwargs):
        return str.__new__(cls, value)


# Common aliases
DOC_TYPE_INVENTORY = DocumentType("inventory")
