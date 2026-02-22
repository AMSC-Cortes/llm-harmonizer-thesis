import hashlib
import json
from harmonizer.utils.lang import infer_fastapi_lang_from_path
from pathlib import Path
from typing import List, Dict,Optional

SUPPORTED_EXT = {".md", ".mdx", ".rst", ".json", ".py"}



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

import re

PY_DOCSTRING_RE = re.compile(r'("""|\'\'\')(.*?)(\1)', re.DOTALL)

def extract_py_nl(text: str) -> str:
    # Extract docstrings
    docstrings = [m.group(2).strip() for m in PY_DOCSTRING_RE.finditer(text)]

    # Extract comments
    comments = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("#"):
            comments.append(s.lstrip("#").strip())

    return "\n".join([x for x in docstrings + comments if x])





def detect_language(text: str, path: Optional[Path] = None) -> str:
    # Si tenemos la ruta, la ruta es la verdad absoluta en FastAPI
    if path:
        parts = [p.lower() for p in path.parts]
        for lang in ["en", "es", "de", "zh", "ja", "ko"]:
            if lang in parts:
                return lang

    # Si no hay ruta, mantenemos tu heurística actual como fallback
    sample = text.lower()
    if any(w in sample for w in [" el ", " la ", " los ", " las ", " una ", " porque ", " para ", " también "]): return "es"
    if any(w in sample for w in [" der ", " die ", " das ", " und ", " nicht ", " für ", " wird ", " mit ", "ß"]): return "de"
    if any(w in sample for w in [" the ", " and "]): return "en"
    
    return "unknown" # Fallback seguro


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
        if path.suffix.lower() not in SUPPORTED_EXT or not path.is_file():
            continue

        # ✅ Define rel_path ANTES de leer contenido
        rel_path = str(path.relative_to(root_path)).replace("\\", "/")

        try:
            raw_content = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue

        ext = path.suffix.lower()
        content = raw_content
        doc_type = "json" if ext == ".json" else "text"
        extraction = "raw"

        if ext == ".py":
            content = extract_py_nl(raw_content)
            doc_type = "code_nl"
            extraction = "py_nl"

        # Skip empty NL from code
        if ext == ".py" and not content.strip():
            continue


        # ✅ language repo-aware primero
        lang = None
        if repo_name == "fastapi":
            lang = infer_fastapi_lang_from_path(rel_path)

        # fallback genérico (si lo usas)
        if not lang:
            lang = detect_language(content)

        if lang == "unknown":
            continue
    

        # ✅ filtro experimental
        allowed = {"en", "es", "de", "zh"}
        if repo_name == "fastapi" and lang not in allowed:
            continue

        artifacts.append(
            {
                "repo": repo_name,
                "path": rel_path,
                "ext": path.suffix.lower(),
                "language": lang,
                "hash": file_hash(path),
                "size_bytes": path.stat().st_size,
                "doc_type": doc_type,
                "extraction": extraction,

            }
        )

    
    return artifacts


def save_manifest(artifacts: List[Dict], out_path: Path):
    """Guarda los artefactos en formato JSONL (una línea por objeto)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for art in artifacts:
            # json.dumps convierte el dict a string y añadimos el salto de línea
            f.write(json.dumps(art, ensure_ascii=False) + "\n")


def infer_language_from_path(path: Path) -> str:
    """
    Determina el idioma basado estrictamente en la jerarquía de carpetas.
    Estructura FastAPI: docs/{lang}/docs/...
    """
    valid_langs = {"en", "es", "de", "zh", "ja", "ko", "pt", "fr", "it", "ru", "tr"}
    
    # Convertimos a partes de ruta (lista de carpetas)
    parts = [p.lower() for p in path.parts]
    
    # Buscamos la carpeta 'docs' que es la raíz de la documentación
    if "docs" in parts:
        idx = parts.index("docs")
        # El código de idioma en FastAPI SIEMPRE está justo después de la primera carpeta 'docs'
        # Ejemplo: docs/es/docs/index.md -> parts[idx + 1] es 'es'
        if idx + 1 < len(parts):
            potential_lang = parts[idx + 1]
            if potential_lang in valid_langs:
                return potential_lang
                
    # Si es un archivo en la raíz del repo o fuera de /docs/, 
    # comprobamos si alguna parte del path es un idioma válido
    for lang in valid_langs:
        if lang in parts:
            return lang
            
    # Por defecto, si no se encuentra en una carpeta específica, asumimos inglés
    # (Esto protege los archivos raíz del repo)
    return "en"

