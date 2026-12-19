"""Processing pipeline used for retrying problematic cases."""

from __future__ import annotations

import traceback
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from .store import collect_debug_info


def classify_document_blocks(blocks) -> str:
    """Heuristic document type classification from OCR blocks."""
    text = " ".join(str(b.get("text", "") if isinstance(b, dict) else b) for b in (blocks or [])).lower()
    if "ведомост" in text or "инвентар" in text or "товар" in text:
        return "inventory"
    return "unknown"


def _ocr_blocks(path: Path):
    from app.ocr.service import recognize

    return recognize(path)


def process_document(path, document_type: Optional[str] = None, **kwargs) -> Tuple[bool, Optional[Dict[str, Any]], Dict[str, Any]]:
    """Try to process a file end-to-end. Returns (success, result, debug)."""
    p = Path(path)
    debug: Dict[str, Any] = {"file": str(p), "stages": []}
    try:
        if not p.is_file():
            raise FileNotFoundError(f"File not found: {p}")
        debug["stages"].append("file_check")
        blocks = _ocr_blocks(p)
        debug["stages"].append("ocr")
        debug["ocr_blocks"] = len(blocks or [])
        if not blocks:
            raise ValueError("OCR returned no text blocks")
        dtype = document_type or classify_document_blocks(blocks)
        debug["document_type"] = dtype
        # Optional document-type specific processing
        try:
            from app.documents.registry import DocumentTypeRegistry

            processor = DocumentTypeRegistry.get(dtype)
            if processor is not None and hasattr(processor, "process"):
                parsed = processor.process(blocks)
            else:
                parsed = {"blocks": blocks, "rows": [], "meta": {}}
        except Exception:
            parsed = {"blocks": blocks, "rows": [], "meta": {}}
        debug["stages"].append("parse")
        debug["parsed"] = parsed
        # Validate rows if present
        rows = (parsed or {}).get("rows") if isinstance(parsed, dict) else None
        if rows:
            from app.core import validate

            validate(rows)
            debug["stages"].append("validate")
        result = {"file": str(p), "blocks": blocks, "document_type": dtype, "parsed": parsed}
        debug["success"] = True
        return True, result, debug
    except Exception as e:
        debug.update(collect_debug_info(e))
        debug["success"] = False
        return False, None, debug


# Aliases
process_file = process_document
try_process_file = process_document
process_case = process_document
