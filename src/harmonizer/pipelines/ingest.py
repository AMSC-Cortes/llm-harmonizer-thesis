import hashlib
import json
from pathlib import Path
from typing import List, Dict

SUPPORTED_EXT = {".md", ".mdx", ".rst", ".json"}


EXCLUDED_DIRS = {
    ".venv",
    "__pycache__",
    ".git",
    ".pytest_cache",
    "node_modules",
    "dist",
    "build",
    ".next",
    ".cache",
}




def detect_language(text: str) -> str:
    # Heurística simple (mejoraremos después)
    sample = text.lower()
    if any(w in sample for w in [" el ", " la ", " los ", " las ", " una "]):
        return "es"
    if any(w in sample for w in [" the ", " and ", " with ", " this "]):
        return "en"
    return "unknown"


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def ingest_repo(repo_name: str, root_path: Path) -> List[Dict]:
    artifacts = []

    for path in root_path.rglob("*"):
        if any(part in EXCLUDED_DIRS for part in path.parts):
            continue
        if path.suffix.lower() in SUPPORTED_EXT and path.is_file():
                
            try:
                content = path.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue

            artifacts.append(
                {
                    "repo": repo_name,
                    "path": str(path.relative_to(root_path)),
                    "ext": path.suffix.lower(),
                    "language": infer_language_from_path(path) or detect_language(content),
                    "hash": file_hash(path),
                    "size_bytes": path.stat().st_size,
                    "doc_type": "json" if path.suffix.lower() == ".json" else "text",

                }
            )

    return artifacts


def save_manifest(artifacts: List[Dict], out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(artifacts, f, indent=2)


def infer_language_from_path(path: Path) -> str | None:
    for part in path.parts:
        p = part.lower()
        if p in {"en", "en-us"}:
            return "en"
        if p in {"es", "es-es", "es-mx"}:
            return "es"
        if p in {"de", "de-de"}:
            return "de"
        if p in {"zh", "zh-cn", "zh-hans"}:
            return "zh"
    return None

