from pathlib import Path
from typing import Dict


class IOService:
    """Simple file persistence helpers for the workflow."""

    @staticmethod
    def save_text(path: str, content: str) -> str:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return str(target.resolve())

    @staticmethod
    def save_json(path: str, data: Dict) -> str:
        import json

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return str(target.resolve())
