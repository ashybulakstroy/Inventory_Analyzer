"""Document type classification helpers."""

from __future__ import annotations

from typing import Any, List

from .registry import DocumentTypeRegistry


def classify_document(blocks) -> str:
    text = " ".join(str(b.get("text", "") if isinstance(b, dict) else b) for b in (blocks or [])).lower()
    if "ведомост" in text or "инвентар" in text or "товар" in text:
        return "inventory"
    for name, info in DocumentTypeRegistry.all().items():
        keywords = info.get("keywords") or []
        if any(k.lower() in text for k in keywords):
            return name
    return "unknown"


def classify_document_image(path) -> str:
    try:
        from app.ocr.service import recognize

        blocks = recognize(path)
        return classify_document(blocks)
    except Exception:
        return "inventory"
