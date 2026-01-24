import json
import re
from pathlib import Path
from typing import Dict, Any, List, Tuple, Iterable
from collections import defaultdict


LANG_DIRS = {"en", "es", "de", "pt", "fr", "it", "zh", "ja", "ko", "ru", "ar", "tr"}


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def normalize_title(title: str | None) -> str:
    """
    Normaliza títulos para matching:
    - lower
    - elimina anchors tipo { #something }
    - elimina backticks y puntuación básica
    - colapsa espacios
    """
    if not title:
        return ""
    t = title.lower().strip()
    t = re.sub(r"\{[^}]*#.*?\}", "", t)  # elimina { #anchor }
    t = t.replace("`", "")
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def normalize_path_for_lang(path_str: str) -> str:
    """
    Normaliza paths quitando indicadores de idioma en rutas.
    Ejemplos:
    - docs\\de\\docs\\advanced\\x.md  -> docs\\docs\\advanced\\x.md
    - docs\\en\\docs\\advanced\\x.md  -> docs\\docs\\advanced\\x.md
    """
    parts = Path(path_str).parts
    cleaned = []
    skip_next = False

    # Heurística: si aparece un directorio de idioma, se omite
    for p in parts:
        pl = p.lower()
        if pl in LANG_DIRS:
            continue
        cleaned.append(p)

    return str(Path(*cleaned))


def align_segments(
    segments_path: Path,
    source_lang: str = "en",
    target_langs: List[str] | None = None,
) -> Dict[str, Any]:
    """
    Alinea segmentos por (path_normalized, level, title_normalized).

    Returns:
        {
          "pairs": [ {source, target, key, score} ... ],
          "summary": {...}
        }
    """
    if target_langs is None:
        target_langs = ["es", "de"]

    # Index: (norm_path, level, norm_title) -> list of segments
    index: Dict[Tuple[str, int | None, str], List[Dict[str, Any]]] = defaultdict(list)

    all_segments = list(read_jsonl(segments_path))
    for s in all_segments:
        lang = (s.get("language") or "unknown").lower()
        norm_path = normalize_path_for_lang(s["path"])
        level = s.get("level")
        norm_title = normalize_title(s.get("title"))

        key = (norm_path, level, norm_title)
        index[key].append(s)

    pairs = []
    attempted = 0
    matched = 0

    for key, group in index.items():
        # separa por idioma
        by_lang = defaultdict(list)
        for s in group:
            by_lang[(s.get("language") or "unknown").lower()].append(s)

        src = by_lang.get(source_lang, [])
        if not src:
            continue

        for tl in target_langs:
            tgt = by_lang.get(tl, [])
            attempted += len(src)

            # Si hay 1-1 exacto, alinea directo
            if len(src) == 1 and len(tgt) == 1:
                pairs.append(
                    {
                        "key": {"path": key[0], "level": key[1], "title_norm": key[2]},
                        "source": src[0],
                        "target": tgt[0],
                        "score": 1.0,
                        "method": "exact_key",
                    }
                )
                matched += 1
            # Si hay múltiples candidatos, toma el primero (baseline)
            elif len(src) >= 1 and len(tgt) >= 1:
                pairs.append(
                    {
                        "key": {"path": key[0], "level": key[1], "title_norm": key[2]},
                        "source": src[0],
                        "target": tgt[0],
                        "score": 0.8,
                        "method": "multi_candidate_first",
                    }
                )
                matched += 1

    summary = {
        "total_segments": len(all_segments),
        "source_lang": source_lang,
        "target_langs": target_langs,
        "aligned_pairs": len(pairs),
        "match_rate_proxy": (matched / attempted) if attempted else 0.0,
    }

    return {"summary": summary, "pairs": pairs}


def save_alignment(report: Dict[str, Any], out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
