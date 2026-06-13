from __future__ import annotations

import json
from pathlib import Path

from nullify.models import ClaimVerdict


class CritiqueLogger:
    def __init__(self, path: Path) -> None:
        self.path = path

    def write(self, verdict: ClaimVerdict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(verdict.model_dump(mode="json"), ensure_ascii=False) + "\n")
