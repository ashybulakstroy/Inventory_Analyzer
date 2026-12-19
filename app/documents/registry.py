"""Registry for document types and their processors."""

from __future__ import annotations

from typing import Any, Dict, Optional, Type

_REGISTRY: Dict[str, Dict[str, Any]] = {}


class DocumentTypeRegistry:
    @classmethod
    def register(cls, name, processor=None, description: str = "", labels: Optional[list] = None, **kwargs):
        key = str(name)
        info = {"name": key, "description": description, "labels": labels or [], **kwargs}
        if processor is not None:
            info["processor"] = processor
            info["processor_class"] = processor if isinstance(processor, type) else type(processor)
        _REGISTRY[key] = info
        return info

    @classmethod
    def get(cls, name):
        info = _REGISTRY.get(str(name))
        if info is None:
            return None
        if "processor" in info:
            proc = info["processor"]
            if isinstance(proc, type):
                try:
                    return proc()
                except Exception:
                    return proc
            return proc
        return None

    @classmethod
    def get_info(cls, name):
        return _REGISTRY.get(str(name))

    @classmethod
    def all(cls):
        return dict(_REGISTRY)

    @classmethod
    def names(cls):
        return list(_REGISTRY.keys())

    @classmethod
    def unregister(cls, name):
        return _REGISTRY.pop(str(name), None) is not None


def register_document_type(*args, **kwargs):
    return DocumentTypeRegistry.register(*args, **kwargs)


def get_processor(name):
    return DocumentTypeRegistry.get(name)


def list_document_types():
    return DocumentTypeRegistry.names()
