from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException

from .store import add_case, list_cases, get_case, remove_case, update_case
from .processor import process_document
from .runner import retry_case, retry_all_cases

router = APIRouter(prefix="/cases", tags=["cases"])


@router.get("")
def cases_list(status: Optional[str] = None):
    return list_cases(status=status)


@router.post("")
def cases_create(payload: Dict[str, Any]):
    case = add_case(
        file=payload.get("file") or payload.get("path") or payload.get("source"),
        reason=payload.get("reason", ""),
        debug=payload.get("debug"),
        stage=payload.get("stage", "processing"),
        document_type=payload.get("document_type", ""),
    )
    from dataclasses import asdict

    return asdict(case)


@router.get("/{case_id}")
def cases_get(case_id: str):
    c = get_case(case_id)
    if c is None:
        raise HTTPException(404, "Case not found")
    return c


@router.delete("/{case_id}")
def cases_delete(case_id: str):
    if not remove_case(case_id):
        raise HTTPException(404, "Case not found")
    return {"ok": True}


@router.post("/{case_id}/retry")
def cases_retry(case_id: str, payload: Dict[str, Any] = None):
    payload = payload or {}
    return retry_case(case_id, remove_on_success=payload.get("remove_on_success", True), document_type=payload.get("document_type"))


@router.post("/retry-all")
def cases_retry_all(payload: Dict[str, Any] = None):
    payload = payload or {}
    return retry_all_cases(remove_on_success=payload.get("remove_on_success", True))


@router.post("/process-file")
def cases_process_file(payload: Dict[str, Any]):
    path = payload.get("file") or payload.get("path") or payload.get("source")
    if not path:
        raise HTTPException(400, "file is required")
    success, result, debug = process_document(path, document_type=payload.get("document_type"))
    if not success:
        case = add_case(file=path, reason=debug.get("error", "processing failed"), debug=debug, stage="processing", document_type=debug.get("document_type", ""))
        from dataclasses import asdict

        return {"ok": False, "case": asdict(case), "debug": debug}
    return {"ok": True, "result": result, "debug": debug}
