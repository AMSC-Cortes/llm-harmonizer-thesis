import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple, Optional
from collections import defaultdict
from difflib import SequenceMatcher

import numpy as np

# Reusa tus constantes/helpers si ya existen en align_embeddings.py
LANG_DIRS = {
    "en", "es", "de", "fr", "it", "pt", "zh", "ja", "ko", "ru", "ar", "tr",
    "nl", "sv", "no", "da", "fi", "pl", "cs", "hu", "ro", "bg", "el", "he",
    "uk",  # importante para FastAPI: Ukrainian
}

ANCHOR_RE = re.compile(r"\{\s*#([A-Za-z0-9\-_]+)\s*\}")

TECH_INVARIANTS = {
    "http", "https", "api", "json", "jwt", "oauth", "oauth2",
    "docker", "dockerfile", "pip", "poetry", "npm", "yarn",
    "get", "post", "put", "delete", "patch", "websocket", "websockets",
    "sql", "cli", "yaml", "toml",
}

def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)

def normalize_path_for_lang(path_str: str) -> str:
    parts = Path(path_str).parts
    cleaned = [p for p in parts if p.lower() not in LANG_DIRS]
    return str(Path(*cleaned))

def _bucket_key(seg: Dict[str, Any]) -> Tuple[str, int]:
    norm_path = normalize_path_for_lang(seg.get("path") or "")
    level = int(seg.get("level"))
    return (norm_path, level)

def extract_anchor(title: str) -> Optional[str]:
    if not title:
        return None
    m = ANCHOR_RE.search(title)
    return m.group(1) if m else None

def strip_anchor(title: str) -> str:
    if not title:
        return ""
    return ANCHOR_RE.sub("", title).strip()

def normalize_title_basic(title: str) -> str:
    t = strip_anchor(title).lower()
    # quita puntuación simple
    t = re.sub(r"[^a-z0-9\s\-_]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

def lexical_similarity(a: str, b: str) -> float:
    a_n = normalize_title_basic(a)
    b_n = normalize_title_basic(b)
    if not a_n or not b_n:
        return 0.0
    return float(SequenceMatcher(None, a_n, b_n).ratio())

def tech_overlap(a: str, b: str) -> float:
    a_n = normalize_title_basic(a)
    b_n = normalize_title_basic(b)
    if not a_n or not b_n:
        return 0.0
    a_tokens = set(a_n.split())
    b_tokens = set(b_n.split())
    a_tech = {t for t in a_tokens if t in TECH_INVARIANTS}
    b_tech = {t for t in b_tokens if t in TECH_INVARIANTS}
    if not a_tech and not b_tech:
        return 0.0
    inter = len(a_tech.intersection(b_tech))
    union = len(a_tech.union(b_tech)) + 1e-9
    return float(inter / union)

def order_proximity(src_id: int, tgt_id: int) -> float:
    d = abs(int(src_id) - int(tgt_id))
    # función por tramos, fácil de justificar
    if d <= 1:
        return 1.0
    if d <= 3:
        return 0.7
    if d <= 6:
        return 0.4
    if d <= 10:
        return 0.2
    return 0.0

def score_rules(src: Dict[str, Any], tgt: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
    """
    Devuelve score_rules y evidencia (para auditoría).
    """
    src_title = src.get("title") or ""
    tgt_title = tgt.get("title") or ""

    a_src = extract_anchor(src_title)
    a_tgt = extract_anchor(tgt_title)

    # Anchor exact match: decisión fuerte
    if a_src and a_tgt and a_src == a_tgt:
        return 1.0, {
            "rule": "anchor_exact",
            "anchor_src": a_src,
            "anchor_tgt": a_tgt,
        }

    # fallback scoring
    s_order = order_proximity(src.get("segment_id", -1), tgt.get("segment_id", -1))
    s_lex = lexical_similarity(src_title, tgt_title)
    s_tech = tech_overlap(src_title, tgt_title)

    # pesos (ajustables por repo; estos funcionan bien como baseline)
    score = 0.55 * s_order + 0.35 * s_lex + 0.10 * s_tech
    score = max(0.0, min(1.0, float(score)))

    return score, {
        "rule": "weighted_fallback",
        "anchor_src": a_src,
        "anchor_tgt": a_tgt,
        "order": s_order,
        "lexical": s_lex,
        "tech": s_tech,
    }

def align_with_rules(
    segments_path: Path,
    source_lang: str = "de", # Default extranjero
    target_lang: str = "en", # Target inglés
    top_k: int = 3,
    threshold: float = 0.80,
) -> Dict[str, Any]:
    """
    Alinea por reglas determinísticas dentro de buckets (normalized_path, level).
    Retorna top-k candidatos por segmento fuente, filtrando por threshold.
    """

    src_all = [
        s for s in read_jsonl(segments_path)
        if (s.get("language") or "").lower() == source_lang.lower()
        and s.get("title") is not None
        and s.get("level") is not None
        and (
            source_lang.lower() != "en"
            or str(s.get("path", "")).replace("\\", "/").startswith("docs/en/")
        )
    ]

    tgt_all = [
        s for s in read_jsonl(segments_path)
        if (s.get("language") or "").lower() == target_lang.lower()
        and s.get("title") is not None
        and s.get("level") is not None
    ]


    if not src_all or not tgt_all:
        return {
            "summary": {
                "source_lang": source_lang,
                "target_lang": target_lang,
                "aligned_pairs": 0,
                "note": "No source/target segments found after filtering.",
            },
            "pairs": [],
        }

    tgt_buckets: Dict[Tuple[str, int], List[Dict[str, Any]]] = defaultdict(list)
    for t in tgt_all:
        try:
            tgt_buckets[_bucket_key(t)].append(t)
        except Exception:
            continue

    pairs: List[Dict[str, Any]] = []
    attempted_pairs = 0
    buckets_used = 0
    buckets_missing = 0

    for s in src_all:
        try:
            key = _bucket_key(s)
        except Exception:
            continue

        candidates = tgt_buckets.get(key)
        if not candidates:
            buckets_missing += 1
            continue

        buckets_used += 1

        scored: List[Tuple[float, Dict[str, Any], Dict[str, Any]]] = []
        for t in candidates:
            sc, ev = score_rules(s, t)
            scored.append((sc, t, ev))

        # ordenar por score desc y tomar top_k
        scored.sort(key=lambda x: x[0], reverse=True)
        top = scored[:top_k]
        attempted_pairs += len(top)

        for sc, t, ev in top:
            if sc >= threshold:
                pairs.append(
                    {
                        "source": s,
                        "target": t,
                        "score": float(sc),
                        "method": "rules_topk_gated",
                        "evidence": ev,
                        "bucket_key": {"normalized_path": key[0], "level": key[1]},
                    }
                )

    summary = {
        "source_lang": source_lang,
        "target_lang": target_lang,
        "top_k": top_k,
        "threshold": threshold,
        "source_segments": len(src_all),
        "target_segments": len(tgt_all),
        "aligned_pairs": len(pairs),
        "attempted_pairs": attempted_pairs,
        "buckets_used": buckets_used,
        "buckets_missing": buckets_missing,
        "note": "Rules: anchor_exact (if present), else weighted fallback (order+lexical+tech) within (normalized_path, level) buckets.",
    }

    return {"summary": summary, "pairs": pairs}

def save_alignment_rules(report: Dict[str, Any], out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
