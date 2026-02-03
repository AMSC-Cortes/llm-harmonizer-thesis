import re

_FASTAPI_DOCS_LANG_RE = re.compile(r"(^|[\\/])docs[\\/](?P<lang>[a-z]{2})([\\/]|$)", re.IGNORECASE)

def infer_fastapi_lang_from_path(rel_path: str) -> str | None:
    """
    FastAPI docs are under docs/<lang>/...
    Returns ISO-ish lang code (en, es, de, zh, uk, ...), or None if not a docs/<lang> path.
    """
    m = _FASTAPI_DOCS_LANG_RE.search(rel_path.replace("\\", "/"))
    if not m:
        return None
    return m.group("lang").lower()
