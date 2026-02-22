import json
from pathlib import Path
import difflib
import re

# ====== AJUSTA ESTO ======
REPO_ROOT = Path(r"C:\Users\luzas\Documents\Thesis LLM Harmonizer\src")
LEDGER_PATH = Path(r"data\runs\myrepo\04_hybrid\ledger_code_to_en.jsonl")
HARMONIZED_DIR = Path(r"data\runs\myrepo\05_harmonize\CODE\rejected")
OUT_DIR = Path(r"data\runs\myrepo\06_diff\CODE")
# =========================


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

def iter_ledger():
    with LEDGER_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def make_artifact_id(repo: str, path: str, seg: int, src_lang: str, tgt_lang: str) -> str:
    artifact_id = f"{repo}__{path}__seg{seg}__{src_lang}_to_{tgt_lang}"
    return artifact_id.replace("\\", "_").replace("/", "_").replace(" ", "_")

count = 0
missing_txt = 0
missing_src = 0

for row in iter_ledger():
    src = row.get("source") or {}
    repo = src.get("repo", "unknown")
    path = src.get("path")
    src_lang = src.get("language", "unknown")
    seg = src.get("segment_id", 0)
    tgt_lang = row.get("target_lang") or "en"

    if not path or not str(path).lower().endswith(".py"):
        continue

    artifact_id = make_artifact_id(repo, path, seg, src_lang, tgt_lang)

    out_txt = HARMONIZED_DIR / f"{artifact_id}.txt"
    if not out_txt.exists():
        missing_txt += 1
        continue

    src_py = REPO_ROOT / path
    if not src_py.exists():
        missing_src += 1
        continue

    raw = src_py.read_text(encoding="utf-8", errors="ignore")
    original = extract_py_nl(raw).strip()
    harmonized = out_txt.read_text(encoding="utf-8", errors="ignore").strip()

    if not original or not harmonized:
        continue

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
print(f"missing .txt outputs: {missing_txt}")
print(f"missing source .py files: {missing_src}")
