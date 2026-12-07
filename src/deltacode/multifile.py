"""Explicit file-scoped evidence and conservative patch aggregation."""
from collections import Counter
from dataclasses import dataclass
from pathlib import PurePosixPath

from .representation import FEATURES, local_vector, represent


@dataclass(frozen=True)
class FileChange:
    path: str
    language: str
    before: str | None
    after: str | None


def represent_patch(files):
    per_file = []
    paths = set()
    signed = Counter({name: 0 for name in FEATURES})
    local = Counter(local_vector([]))
    for file in files:
        if (not file.path or file.path in paths or PurePosixPath(file.path).is_absolute()
            or ".." in PurePosixPath(file.path).parts
            or (file.before is None and file.after is None)):
            raise ValueError(f"Invalid or repeated file change {file.path!r}")
        paths.add(file.path)
        change_type = (
            "addition" if file.before is None else "deletion" if file.after is None else "modification"
        )
        evidence = represent(file.before or "", file.after or "", file.language)
        per_file.append({"path": file.path, "language": file.language, "change_type": change_type,
                         "evidence": evidence})
        if evidence["available"]:
            signed.update(evidence["signed"])
            local.update(local_vector(evidence["events"]))
    if not per_file:
        raise ValueError("A patch requires at least one file change")
    available = all(item["evidence"]["available"] for item in per_file)
    return {"available": available, "files": per_file, "signed": dict(signed) if available else None,
            "local": dict(local) if available else None}
