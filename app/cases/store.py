"""Persistent store for problematic (failed) processing cases."""

from __future__ import annotations

import json
import traceback
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.database.db import ROOT


DEFAULT_ROOT = ROOT / "data" / "failed_cases"


def _root(root: Optional[Path] = None) -> Path:
    r = Path(root) if root is not None else DEFAULT_ROOT
    r.mkdir(parents=True, exist_ok=True)
    return r


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class FailedCase:
    id: str = ""
    file: str = ""
    created_at: str = ""
    stage: str = "processing"
    reason: str = ""
    debug: Dict[str, Any] = field(default_factory=dict)
    document_type: str = ""
    retries: int = 0
    status: str = "open"
    last_retry_at: Optional[str] = None

    def __post_init__(self):
        if not self.id:
            self.id = uuid.uuid4().hex
        if not self.created_at:
            self.created_at = _now()


def _case_path(root: Path, case_id: str) -> Path:
    return root / f"case_{case_id}.json"


def collect_debug_info(exc: Optional[BaseException] = None, **kwargs: Any) -> Dict[str, Any]:
    info: Dict[str, Any] = dict(kwargs)
    if exc is not None:
        info.setdefault("error", str(exc))
        info.setdefault("exception_type", type(exc).__name__)
        info.setdefault("traceback", traceback.format_exc())
    info.setdefault("collected_at", _now())
    return info


def add_case(
    file,
    reason: str = "",
    debug: Optional[Dict[str, Any]] = None,
    stage: str = "processing",
    document_type: str = "",
    root=None,
    case_id: Optional[str] = None,
) -> FailedCase:
    case = FailedCase(
        id=case_id or "",
        file=str(file),
        reason=reason or (debug or {}).get("error", ""),
        debug=debug or {},
        stage=stage,
        document_type=document_type,
    )
    r = _root(root)
    _case_path(r, case.id).write_text(
        json.dumps(asdict(case), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return case


# Aliases
record_failure = add_case
record_failed_case = add_case
add_failed_case = add_case
save_case = add_case


def list_cases(root=None, status: Optional[str] = None) -> List[Dict[str, Any]]:
    r = _root(root)
    out: List[Dict[str, Any]] = []
    for p in sorted(r.glob("case_*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if status and data.get("status") != status:
            continue
        out.append(data)
    return out


def get_case(case_id: str, root=None) -> Optional[Dict[str, Any]]:
    r = _root(root)
    p = _case_path(r, case_id)
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def update_case(case_id: str, root=None, **kwargs: Any) -> Optional[Dict[str, Any]]:
    data = get_case(case_id, root=root)
    if data is None:
        return None
    data.update(kwargs)
    r = _root(root)
    _case_path(r, case_id).write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return data


def remove_case(case_id: str, root=None) -> bool:
    r = _root(root)
    p = _case_path(r, case_id)
    if p.is_file():
        try:
            p.unlink()
            return True
        except Exception:
            return False
    return False


# Aliases
delete_case = remove_case
resolve_case = remove_case
remove_problem_case = remove_case
delete_failed_case = remove_case


def clear_cases(root=None) -> int:
    r = _root(root)
    n = 0
    for p in r.glob("case_*.json"):
        try:
            p.unlink()
            n += 1
        except Exception:
            pass
    return n
