import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from collections import defaultdict

def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def write_jsonl(rows: Iterable[Dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def _seg_uid(seg: Dict[str, Any]) -> str:
    # UID estable para join: repo|path|lang|segment_id|level
    return "|".join([
        str(seg.get("repo", "")),
        str(seg.get("path", "")),
        str(seg.get("language", "")),
        str(seg.get("segment_id", "")),
        str(seg.get("level", "")),
    ])

def _tgt_uid(seg: Dict[str, Any]) -> str:
    # UID estable del target (sin language del source)
    return "|".join([
        str(seg.get("repo", "")),
        str(seg.get("path", "")),
        str(seg.get("language", "")),
        str(seg.get("segment_id", "")),
        str(seg.get("level", "")),
    ])

def index_pairs_by_source(pairs: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    idx: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for p in pairs:
        s = p.get("source") or {}
        idx[_seg_uid(s)].append(p)
    return idx

def best_candidate(pairs: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not pairs:
        return None
    return max(pairs, key=lambda x: float(x.get("score", 0.0)))

def decide(
    rules_best: Optional[Dict[str, Any]],
    emb_best: Optional[Dict[str, Any]],
    T_rules_high: float = 0.95,
    T_rules_med: float = 0.80,
    T_embed: float = 0.82,      # Bajamos ligeramente de 0.85 a 0.82 para rescatar más Chino/Uk
    conflict_strong: float = 0.88,
) -> Dict[str, Any]:
    """
    Devuelve decision dict con lógica mejorada para idiomas no latinos.
    """
    rb = float(rules_best["score"]) if rules_best else None
    eb = float(emb_best["score"]) if emb_best else None

    rules_tgt = _tgt_uid((rules_best or {}).get("target", {})) if rules_best else None
    emb_tgt = _tgt_uid((emb_best or {}).get("target", {})) if emb_best else None

    # 1) PRIORIDAD: Consenso (Si ambos coinciden, bajamos la guardia)
    # Si apuntan al mismo target, aceptamos scores desde 0.75
    if rules_tgt and emb_tgt and rules_tgt == emb_tgt:
        if (rb and rb >= 0.75) or (eb and eb >= 0.75):
            return {
                "chosen": rules_best.get("target"),
                "decision_type": "HYBRID",
                "confidence": "HIGH", # Es muy seguro si ambos coinciden
                "rationale": {"rules_score": rb, "embed_score": eb, "note": "consensus_agreement"},
            }

    # 2) Rules high (Anclajes perfectos o casi perfectos)
    if rb is not None and rb >= T_rules_high:
        return {
            "chosen": (rules_best or {}).get("target"),
            "decision_type": "RULES_ONLY",
            "confidence": "HIGH",
            "rationale": {"rules_score": rb, "embed_score": eb, "note": "rules_high"},
        }

    # 3) Embed only (Rescate semántico para Chino/Ucraniano)
    # Aquí es donde 'About Pydantic' o 'Introducción' se salvan si las reglas fallan
    if eb is not None and eb >= T_embed:
        conf = "HIGH" if eb >= 0.90 else "MED"
        return {
            "chosen": (emb_best or {}).get("target"),
            "decision_type": "EMBED_ONLY",
            "confidence": conf,
            "rationale": {"rules_score": rb, "embed_score": eb, "note": "embed_threshold_rescue"},
        }

    # 4) Conflict strong (Solo si ambos existen, discrepan y la IA es muy fuerte)
    if rb is not None and eb is not None and rules_tgt != emb_tgt and eb >= conflict_strong:
        return {
            "chosen": (emb_best or {}).get("target"),
            "decision_type": "CONFLICT",
            "confidence": "LOW",
            "rationale": {"rules_score": rb, "embed_score": eb, "note": "strong_embed_disagrees"},
        }

    # 5) Fallback: Si las reglas son medianamente buenas pero no hubo consenso ni embed fuerte
    if rb is not None and rb >= T_rules_med:
         return {
            "chosen": (rules_best or {}).get("target"),
            "decision_type": "RULES_ONLY",
            "confidence": "LOW",
            "rationale": {"rules_score": rb, "embed_score": eb, "note": "rules_fallback_low_conf"},
        }

    # 6) Realmente no hay match
    return {
        "chosen": None,
        "decision_type": "UNMATCHED",
        "confidence": "LOW",
        "rationale": {"rules_score": rb, "embed_score": eb, "note": "no_candidate_passed"},
    }

def merge_rules_and_embeddings(
    segments_path: Path,
    rules_report_path: Path,
    emb_report_path: Path,
    out_ledger_path: Path,
    source_lang: str = "en",
    target_lang: str = "de",
    top_k_keep: int = 3,
) -> Dict[str, Any]:
    """
    Crea ledger JSONL con decisión única por segmento fuente EN para un target_lang.
    """

    rules_report = read_json(rules_report_path)
    emb_report = read_json(emb_report_path)

    rules_pairs = rules_report.get("pairs", [])
    emb_pairs = emb_report.get("pairs", [])

    rules_by_src = index_pairs_by_source(rules_pairs)
    emb_by_src = index_pairs_by_source(emb_pairs)

    # Para iterar solo segmentos source existentes: usa rules+emb keys
    all_src_keys = set(rules_by_src.keys()).union(set(emb_by_src.keys()))

    ledger_rows: List[Dict[str, Any]] = []
    stats = {"total_sources": 0, "matched": 0, "unmatched": 0, "conflicts": 0,
             "rules_only": 0, "embed_only": 0, "hybrid": 0}

    for src_key in all_src_keys:
        rlist = sorted(rules_by_src.get(src_key, []), key=lambda x: float(x.get("score", 0.0)), reverse=True)[:top_k_keep]
        elist = sorted(emb_by_src.get(src_key, []), key=lambda x: float(x.get("score", 0.0)), reverse=True)[:top_k_keep]

        rules_best = rlist[0] if rlist else None
        emb_best = elist[0] if elist else None

        # source segment (toma de rules o emb)
        src_seg = (rules_best or emb_best).get("source") if (rules_best or emb_best) else None
        if not src_seg:
            continue

        decision = decide(rules_best, emb_best)

        row = {
            "source": src_seg,
            "target_lang": target_lang,
            "rules_topk": [
                {"target": p.get("target"), "score": float(p.get("score", 0.0)), "evidence": p.get("evidence")}
                for p in rlist
            ],
            "emb_topk": [
                {"target": p.get("target"), "score": float(p.get("score", 0.0))}
                for p in elist
            ],
            "final": {
                "chosen_target": decision["chosen"],
                "decision_type": decision["decision_type"],
                "confidence": decision["confidence"],
                "rationale": decision["rationale"],
            },
        }

        stats["total_sources"] += 1
        if decision["decision_type"] == "UNMATCHED":
            stats["unmatched"] += 1
        else:
            stats["matched"] += 1

        if decision["decision_type"] == "CONFLICT":
            stats["conflicts"] += 1
        elif decision["decision_type"] == "RULES_ONLY":
            stats["rules_only"] += 1
        elif decision["decision_type"] == "EMBED_ONLY":
            stats["embed_only"] += 1
        elif decision["decision_type"] == "HYBRID":
            stats["hybrid"] += 1

        ledger_rows.append(row)

    write_jsonl(ledger_rows, out_ledger_path)

    summary = {
        "source_lang": source_lang,
        "target_lang": target_lang,
        "rules_report": str(rules_report_path),
        "emb_report": str(emb_report_path),
        "out_ledger": str(out_ledger_path),
        "stats": stats,
    }
    return summary

if __name__ == "__main__":
    print("🚀 Iniciando Hybrid Merge (Lógica de Consenso)")

    # Ruta de entrada donde están tus JSON de reglas y embeddings
    input_dir = Path(r"C:\Users\luzas\Documents\Thesis LLM Harmonizer\data\runs\nightly_full\03_align")
    # Carpeta de salida para los nuevos Ledgers
    output_dir = Path(r"C:\Users\luzas\Documents\Thesis LLM Harmonizer\data\runs\nightly_full\04_hybrid")
    
    output_dir.mkdir(parents=True, exist_ok=True)

    # Idiomas que tienes en esa carpeta
    languages = ["zh", "de", "es", "uk"] 

    for lang in languages:
        print(f"\n📦 Procesando idioma: {lang}...")
        
        # Formatos de nombre exactos proporcionados por el usuario
        rules_in = input_dir / f"align_rules_en_{lang}.json"
        emb_in   = input_dir / f"align_emb_en_{lang}.json"
        ledger_out = output_dir / f"ledger_en_{lang}.jsonl"

        if rules_in.exists() and emb_in.exists():
            print(f"   🔍 Leyendo reglas: {rules_in.name}")
            print(f"   🔍 Leyendo embeddings: {emb_in.name}")
            
            summary = merge_rules_and_embeddings(
                segments_path=input_dir.parent, 
                rules_report_path=rules_in,
                emb_report_path=emb_in,
                out_ledger_path=ledger_out,
                source_lang="en",
                target_lang=lang
            )
            
            s = summary['stats']
            print(f"   ✅ RESULTADO {lang.upper()}:")
            print(f"      - Total procesados: {s['total_sources']}")
            print(f"      - Matches exitosos: {s['matched']}")
            print(f"      - Rescatados por Consenso (Hybrid): {s['hybrid']}")
            print(f"      - Rescatados por IA (Embed Only): {s['embed_only']}")
        else:
            print(f"   ❌ ERROR: Archivos no encontrados para '{lang}'")
            if not rules_in.exists(): print(f"      Falta: {rules_in.name}")
            if not emb_in.exists():   print(f"      Falta: {emb_in.name}")

    print("\n✨ Proceso terminado. Revisa los resultados en 04_hybrid.")