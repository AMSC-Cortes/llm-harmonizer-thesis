import json
from pathlib import Path
from typing import Dict, Any, List


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def segment_record(rec: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Divide un documento parseado en segmentos semánticos basados en headings.

    Estrategia:
    - Cada heading inicia un nuevo segmento
    - Se preserva la jerarquía (level del heading)
    - Si no hay headings, el documento completo es un solo segmento

    Returns
    -------
    List[Dict[str, Any]]
        Lista de segmentos con metadatos y texto asociado
    """
    segments = []
    headings = rec.get("headings", []) or []

    # Caso simple: sin estructura
    if not headings:
        return [
            {
                "repo": rec["repo"],
                "path": rec["path"],
                "language": rec.get("language"),
                "segment_id": 0,
                "title": None,
                "level": None,
                "content_type": "full_doc",
                "source_hash": rec.get("hash"),
            }
        ]

    for idx, h in enumerate(headings):
        segments.append(
            {
                "repo": rec["repo"],
                "path": rec["path"],
                "language": rec.get("language"),
                "segment_id": idx,
                "title": h.get("title"),
                "level": h.get("level"),
                "content_type": "section",
                "source_hash": rec.get("hash"),
            }
        )

    return segments


def segment_from_parsed(in_path: Path, out_jsonl: Path) -> int:
    """
    Ejecuta segmentación semántica sobre un archivo JSONL parseado.

    Parameters
    ----------
    in_path : Path
        Entrada JSONL (resultado de parse_docs)
    out_jsonl : Path
        Salida JSONL con segmentos

    Returns
    -------
    int
        Número total de segmentos generados
    """
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    count = 0

    with out_jsonl.open("w", encoding="utf-8") as out:
        for rec in read_jsonl(in_path):
            segments = segment_record(rec)
            for s in segments:
                out.write(json.dumps(s, ensure_ascii=False) + "\n")
                count += 1

    return count
