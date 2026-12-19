"""Retry runner for problematic cases."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from .store import list_cases, get_case, remove_case, update_case, add_case
from .processor import process_document


def retry_case(case_id: str, root=None, remove_on_success: bool = True, document_type: Optional[str] = None) -> Dict[str, Any]:
    case = get_case(case_id, root=root)
    if case is None:
        return {"ok": False, "reason": "case not found", "case_id": case_id}
    dtype = document_type or case.get("document_type") or None
    success, result, debug = process_document(case.get("file"), document_type=dtype)
    if success:
        # Archive the file and contribute it to the training set (best-effort).
        try:
            import shutil
            from pathlib import Path
            from app.database.db import ROOT
            p = Path(case.get("file"))
            training_type = (result or {}).get("document_type") or dtype or "inventory"
            if p.is_file():
                archive_dir = ROOT / "data" / "archive"
                archive_dir.mkdir(parents=True, exist_ok=True)
                archived = archive_dir / p.name
                if not archived.exists():
                    shutil.copy2(str(p), str(archived))
                tdir = ROOT / "data" / "training" / "documents" / str(training_type)
                tdir.mkdir(parents=True, exist_ok=True)
                tdst = tdir / (archived.name if archived.exists() else p.name)
                if not tdst.exists():
                    shutil.copy2(str(archived if archived.exists() else p), str(tdst))
        except Exception:
            pass
        if remove_on_success:
            remove_case(case_id, root=root)
        return {"ok": True, "removed": remove_on_success, "case_id": case_id, "result": result, "debug": debug}
    update_case(
        case_id,
        root=root,
        retries=int(case.get("retries", 0)) + 1,
        last_retry_at=debug.get("collected_at"),
        reason=debug.get("error", case.get("reason", "")),
        debug=debug,
        status="open",
    )
    return {"ok": False, "removed": False, "case_id": case_id, "debug": debug}


def retry_all_cases(root=None, remove_on_success: bool = True) -> List[Dict[str, Any]]:
    results = []
    for case in list_cases(root=root, status="open"):
        results.append(retry_case(case["id"], root=root, remove_on_success=remove_on_success))
    return results


# Aliases
retry_failed_case = retry_case
retry_failed_cases = retry_all_cases
retry_problem_case = retry_case
retry_problem_cases = retry_all_cases
process_problem_cases = retry_all_cases
run_case_tests = retry_all_cases
test_problem_cases = retry_all_cases


def process_problem_case(case_id: str, root=None, remove_on_success: bool = True):
    return retry_case(case_id, root=root, remove_on_success=remove_on_success)


def process_problem_cases(root=None, remove_on_success: bool = True):
    return retry_all_cases(root=root, remove_on_success=remove_on_success)
