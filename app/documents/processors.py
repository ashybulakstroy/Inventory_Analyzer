"""Per-document-type processing logic."""

from __future__ import annotations

from typing import Any, Dict, List

from .registry import DocumentTypeRegistry


class DocumentProcessor:
    """Base processor for a document type."""

    document_type: str = "unknown"

    def process(self, blocks) -> Dict[str, Any]:
        return {"document_type": self.document_type, "blocks": list(blocks or []), "rows": [], "meta": {}}


class InventoryDocumentProcessor(DocumentProcessor):
    document_type = "inventory"

    def process(self, blocks) -> Dict[str, Any]:
        # Minimal backend processing: keep blocks; detailed parsing is frontend.
        rows = []
        meta = {}
        return {"document_type": self.document_type, "blocks": list(blocks or []), "rows": rows, "meta": meta}


class UnknownDocumentProcessor(DocumentProcessor):
    document_type = "unknown"


# Register defaults
DocumentTypeRegistry.register("inventory", InventoryDocumentProcessor, description="Inventory sheet")
DocumentTypeRegistry.register("unknown", UnknownDocumentProcessor, description="Unknown document type")
