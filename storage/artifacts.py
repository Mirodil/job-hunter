"""JSON artifact persistence without a database."""

import json
from pathlib import Path


def write_json_artifact(path: Path, payload: object) -> Path:
    """Atomically write a human-readable JSON artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
    return path
