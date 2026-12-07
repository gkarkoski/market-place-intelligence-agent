"""Atomic local export of evaluation labels, separate from runtime storage."""

from json import JSONDecodeError, dumps, loads
from pathlib import Path
from tempfile import NamedTemporaryFile

from marketplace_agent.application.interfaces.marketplace import DatasetConflict


def read_ground_truth(path: Path) -> dict[str, object]:
    try:
        content = loads(path.read_text(encoding="utf-8"))
    except (JSONDecodeError, UnicodeError):
        raise DatasetConflict("The evaluation file is not valid UTF-8 JSON.") from None
    if not isinstance(content, dict) or not isinstance(content.get("fingerprint"), str):
        raise DatasetConflict("The evaluation file has no dataset fingerprint.")
    return content


def write_ground_truth(path: Path, payload: dict[str, object]) -> None:
    serialized = dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if path.exists():
        existing = read_ground_truth(path)
        if existing.get("fingerprint") != payload.get("fingerprint"):
            raise DatasetConflict("The evaluation file belongs to a different dataset. Use a new path.")
        if path.read_text(encoding="utf-8") == serialized:
            return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(dir=path.parent, prefix=".ground-truth-", suffix=".tmp", delete=False,
                                   mode="w", encoding="utf-8", newline="\n")
    pending = Path(temporary.name)
    try:
        with temporary:
            temporary.write(serialized)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
