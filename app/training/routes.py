from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, HTTPException

from .trainer import train_cnn
from .dataset import build_dataset

router = APIRouter(prefix="/training", tags=["training"])


@router.get("/types")
def training_types():
    from app.documents.registry import DocumentTypeRegistry

    return DocumentTypeRegistry.names()


@router.post("/train")
def training_train(payload: Dict[str, Any]):
    data_dir = payload.get("data_dir")
    if not data_dir:
        raise HTTPException(400, "data_dir is required")
    try:
        return train_cnn(
            data_dir=data_dir,
            epochs=int(payload.get("epochs", 5)),
            batch_size=int(payload.get("batch_size", 8)),
            lr=float(payload.get("lr", 0.01)),
            size=tuple(payload.get("size", [64, 64])),
            model_path=payload.get("model_path"),
            document_types=payload.get("document_types"),
        )
    except Exception as e:
        raise HTTPException(400, str(e))


@router.post("/dataset/inspect")
def training_inspect(payload: Dict[str, Any]):
    data_dir = payload.get("data_dir")
    if not data_dir:
        raise HTTPException(400, "data_dir is required")
    try:
        X, y, names = build_dataset(data_dir, size=tuple(payload.get("size", [64, 64])))
        return {"classes": names, "samples": int(len(y)), "shape": list(X.shape)}
    except Exception as e:
        raise HTTPException(400, str(e))


@router.get('/status')
def dashboard_status():
    from .manager import status
    return status()


@router.post('/jobs/{network}/{action}')
def start_training_job(network: str, action: str, epochs: int = 24, base: str | None = None):
    from .manager import start
    try:
        return start(network, action, epochs, base=base)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
