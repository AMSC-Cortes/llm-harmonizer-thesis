import json
from pathlib import Path
from typing import Dict, Any, Iterable, List, Tuple
from collections import defaultdict

import numpy as np
from sentence_transformers import SentenceTransformer


# Lista mínima de códigos de idioma comunes en rutas de documentación.
# (No es exhaustiva; si aparecen más, puedes extenderla sin riesgo.)
LANG_DIRS = {
    "en", "es", "de", "fr", "it", "pt", "zh", "ja", "ko", "ru", "ar", "tr",
    "nl", "sv", "no", "da", "fi", "pl", "cs", "hu", "ro", "bg", "el", "he","uk",
}


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    """
    Lee un archivo JSON Lines (JSONL) y produce un diccionario por línea.
    """
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def normalize_path_for_lang(path_str: str) -> str:
    """
    Normaliza una ruta removiendo directorios de idioma frecuentes.
    Esto permite comparar docs equivalentes entre idiomas.

    Ejemplo:
      docs\\de\\docs\\advanced\\events.md  ->  docs\\docs\\advanced\\events.md
    """
    parts = Path(path_str).parts
    cleaned = [p for p in parts if p.lower() not in LANG_DIRS]
    return str(Path(*cleaned))


def build_text_for_embedding(seg: Dict[str, Any]) -> str:
    """
    Texto a embebder:
    - En esta versión, SOLO el título del heading (señal semántica).
    - Los metadatos (path, level, repo, lang) se usan como "gating" duro,
      no como texto para embeddings.
    """
    return (seg.get("title") or "").strip()


def l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    return x / norms


def cosine_sim_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Calcula matriz de similitud coseno entre matrices ya normalizadas.
    """
    return np.matmul(a, b.T)


def _bucket_key(seg: Dict[str, Any]) -> Tuple[str, int]:
    """
    Key de bucket para restringir la búsqueda:
    - normalized_path: evita README.md alineándose con docs arbitrarios
    - heading level: obliga H2 con H2, H3 con H3, etc.
    """
    norm_path = normalize_path_for_lang(seg.get("path") or "")
    level = seg.get("level")
    return (norm_path, int(level))


def align_with_embeddings(
    segments_path: Path,
    source_lang: str = "de", # CAMBIO: Default ahora es idioma extranjero
    target_lang: str = "en", # CAMBIO: Target ahora es inglés
    model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    top_k: int = 3,
    threshold: float = 0.80,
) -> Dict[str, Any]:
    """
    Alinea segmentos entre source_lang y target_lang usando embeddings multilingües,
    aplicando "gating" estructural previo.

    Gating duro:
    - same normalized_path (removiendo directorios de idioma)
    - same heading level

    Embedding:
    - solo se embebe el título (title)
    """

    model = SentenceTransformer(model_name)

# Filtramos solo headings
    src_all = [
        s for s in read_jsonl(segments_path)
        if (s.get("language") or "").lower() == source_lang.lower()
        and s.get("title") is not None
        # Quitamos el filtro de path estricto con barras y usamos una comprobación simple
        and source_lang.lower() in s.get("path", "").lower().replace("\\", "/").split("/")
    ]

    tgt_all = [
        s for s in read_jsonl(segments_path)
        if (s.get("language") or "").lower() == target_lang.lower()
        and s.get("title") is not None
        and target_lang.lower() in s.get("path", "").lower().replace("\\", "/").split("/")
    ]

    # --- INICIO BLOQUE DE DIAGNÓSTICO ---
    print(f"\n[DEBUG] Alineando {source_lang.upper()} -> {target_lang.upper()}")
    print(f"  -> Segmentos Source encontrados: {len(src_all)}")
    print(f"  -> Segmentos Target encontrados: {len(tgt_all)}")
    
    if len(src_all) > 0:
        print(f"  -> Ejemplo Source path: {src_all[0].get('path', 'Sin path')}")
    else:
        print(f"  -> ¡ALERTA! La lista Source ({source_lang}) está vacía. Revisa el filtro.")

    if len(tgt_all) > 0:
        print(f"  -> Ejemplo Target path: {tgt_all[0].get('path', 'Sin path')}")
    # --- FIN BLOQUE DE DIAGNÓSTICO ---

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

    # Bucket target segments por (normalized_path, level)
    tgt_buckets: Dict[Tuple[str, int], List[Dict[str, Any]]] = defaultdict(list)
    for t in tgt_all:
        try:
            tgt_buckets[_bucket_key(t)].append(t)
        except Exception:
            # Si no puede formar key, se ignora
            continue

    pairs: List[Dict[str, Any]] = []
    attempted_pairs = 0
    buckets_used = 0
    buckets_missing = 0

    # Procesar por bucket para reducir falsos positivos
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

        src_text = build_text_for_embedding(s)
        tgt_texts = [build_text_for_embedding(t) for t in candidates]

        # Si el título es vacío, no aporta señal semántica
        if not src_text:
            continue

        # Embed: 1 vs N (por bucket)
        src_emb = model.encode([src_text], batch_size=1, show_progress_bar=False)
        tgt_emb = model.encode(tgt_texts, batch_size=64, show_progress_bar=False)

        src_emb = l2_normalize(np.array(src_emb, dtype=np.float32))
        tgt_emb = l2_normalize(np.array(tgt_emb, dtype=np.float32))

        sim = cosine_sim_matrix(src_emb, tgt_emb)[0]  # (N,)

        # top-k dentro del bucket
        best_idx = np.argsort(-sim)[:top_k]
        attempted_pairs += len(best_idx)

        for j in best_idx:
            score = float(sim[j])
            if score >= threshold:
                pairs.append(
                    {
                        "source": s,
                        "target": candidates[int(j)],
                        "score": score,
                        "method": "embeddings_topk_gated",
                        "bucket_key": {"normalized_path": key[0], "level": key[1]},
                    }
                )

    summary = {
        "source_lang": source_lang,
        "target_lang": target_lang,
        "model": model_name,
        "top_k": top_k,
        "threshold": threshold,
        "source_segments": len(src_all),
        "target_segments": len(tgt_all),
        "aligned_pairs": len(pairs),
        "attempted_pairs": attempted_pairs,
        "buckets_used": buckets_used,
        "buckets_missing": buckets_missing,
        "note": "Gated by (normalized_path, heading level); embedding over title only.",
    }

    return {"summary": summary, "pairs": pairs}


def save_alignment(report: Dict[str, Any], out_path: Path):
    """
    Guarda el reporte de alineación como JSON con indentación legible.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
