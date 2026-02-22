import json, os
from pathlib import Path
import difflib, re

# ==== EDITA ESTAS 3 RUTAS ====
REPO_ROOT = Path(r"C:\Users\luzas\Documents\Thesis LLM Harmonizer\src")
AUDIT_PATH = Path(r"data\runs\myrepo\05_harmonize\CODE\audit_log.jsonl")
OUT_DIR = Path(r"data\runs\myrepo\06_diff\CODE_REAL")

OUT_DIR.mkdir(parents=True, exist_ok=True)

PY_DOCSTRING_RE = re.compile(r'("""|\'\'\')(.*?)(\1)', re.DOTALL)

def extract_py_nl(text: str) -> str:
    docstrings = [m.group(2).strip() for m in PY_DOCSTRING_RE.finditer(text)]
    comments = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("#"):
            comments.append(s.lstrip("#").strip())
        elif "#" in line:
            tail = line.split("#", 1)[1].strip()
            if tail:
                comments.append(tail)
    return "\n".join([x for x in docstrings + comments if x])

def iter_audit():
    with AUDIT_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def artifact_to_relpath(artifact_id: str) -> str:
    # myrepo__harmonizer_analyzer.py__seg0__de_to_en
    parts = artifact_id.split("__")
    if len(parts) < 3:
        return ""
    return parts[1].replace("_", "/")  # careful: you replaced "/" earlier; here path already has "/"
    # If your artifact_id replaced "/" with "_", you may need a map. Better approach below.

def guess_relpath_from_artifact_id(artifact_id: str) -> str:
    # safer: take middle chunk between repo__ and __seg
    s = artifact_id
    s = s.split("__", 1)[1]              # remove repo__
    s = s.rsplit("__seg", 1)[0]          # remove __seg...
    return s.replace("_", "/")           # heuristic

count = 0
for rec in iter_audit():
    if rec.get("operation") != "harmonize":
        continue
    if rec.get("decision") != "ACCEPT":
        continue

    artifact_id = rec["artifact_id"]

    out_txt = AUDIT_PATH.parent / f"{artifact_id}.txt"
    if not out_txt.exists():
        continue

    rel_path = guess_relpath_from_artifact_id(artifact_id)
    src_py = REPO_ROOT / rel_path
    if not src_py.exists():
        # if heuristic fails, skip
        continue

    raw = src_py.read_text(encoding="utf-8", errors="ignore")
    original = extract_py_nl(raw)
    harmonized = out_txt.read_text(encoding="utf-8", errors="ignore")

    diff = difflib.unified_diff(
        original.splitlines(),
        harmonized.splitlines(),
        fromfile="original_py_nl",
        tofile="harmonized_en",
        lineterm=""
    )

    (OUT_DIR / f"{artifact_id}.diff.md").write_text("\n".join(diff), encoding="utf-8")
    count += 1

print(f"OK: wrote {count} diffs in {OUT_DIR}")
