"""
run_pipeline.py
Orquestador reproducible (end-to-end) para el proyecto "LLM-Based Multilingual Documentation Harmonizer".

Diseño:
- CLI (typer) = ejecución manual de etapas individuales.
- run_pipeline.py (argparse) = ejecución full, reproducible, con run_id y outputs organizados.

Estructura de salida por corrida:
data/runs/<run_id>/
  00_manifest/<repo>_manifest.json
  01_parsed/<repo>_parsed.jsonl
  02_segments/<repo>_segments.jsonl
  03_align/
     align_rules_<src>_<tgt>.json
     align_emb_<src>_<tgt>.json
     align_rules_<src>_index.json
     align_emb_<src>_index.json
  04_hybrid/
     ledger_<src>_<tgt>.jsonl
     hybrid_summary_<src>.json
  05_harmonize/
     <tgt>/audit_log.jsonl + outputs del harmonizer
  run_config.json
  metrics.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Pipelines (core)
from harmonizer.pipelines.ingest import ingest_repo, save_manifest
from harmonizer.pipelines.parse_docs import parse_from_manifest
from harmonizer.pipelines.segment_docs import segment_from_parsed
from harmonizer.pipelines.align_rules import align_with_rules, save_alignment_rules
from harmonizer.pipelines.align_embeddings import align_with_embeddings, save_alignment as save_alignment_embed
from harmonizer.pipelines.merge_hybrid import merge_rules_and_embeddings
from harmonizer.pipelines.harmonize import run_harmonizer_batch


# -----------------------------
# Utils
# -----------------------------

def utc_now_iso() -> str:
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


def safe_mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, obj: dict) -> None:
    safe_mkdir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def read_langs_from_segments(segments_jsonl: Path) -> List[str]:
    langs = set()
    with segments_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            lang = (obj.get("language") or "").strip().lower()
            if lang:
                langs.add(lang)
    langs.discard("")
    langs.discard("unknown")
    return sorted(langs)


def parse_steps(raw: str) -> List[str]:
    # e.g. "ingest,parse,segment,align,hybrid,harmonize"
    steps = [s.strip().lower() for s in raw.split(",") if s.strip()]
    return steps


# -----------------------------
# Config dataclasses
# -----------------------------

@dataclass
class RunConfig:
    run_id: str
    created_at_utc: str
    repo_name: str
    repo_path: str
    canonical_lang: str
    target_langs: List[str]
    thresholds: Dict[str, float]
    top_k: int
    top_k_keep: int
    emb_model_name: str
    harmonize_dry_run: bool
    harmonize_limit_per_lang: int
    steps: List[str]


# -----------------------------
# Stage runners
# -----------------------------

def stage_ingest(repo_name: str, repo_path: Path, out_manifest: Path) -> Dict[str, int]:
    artifacts = ingest_repo(repo_name, repo_path)
    save_manifest(artifacts, out_manifest)
    return {"files_ingested": len(artifacts)}


def stage_parse(repo_name: str, repo_path: Path, manifest: Path, out_parsed: Path) -> Dict[str, int]:
    n = parse_from_manifest(manifest, repo_path, out_parsed)
    return {"docs_parsed": int(n)}


def stage_segment(inp_parsed: Path, out_segments: Path) -> Dict[str, int]:
    n = segment_from_parsed(inp_parsed, out_segments)
    return {"segments_created": int(n)}


def stage_align_rules(
    segments: Path,
    out_dir: Path,
    source_lang: str,
    targets: List[str],
    top_k: int,
    threshold: float,
) -> Dict[str, object]:
    safe_mkdir(out_dir)
    outputs = []
    for tgt in targets:
        out_path = out_dir / f"align_rules_{source_lang}_{tgt}.json"
        report = align_with_rules(
            segments,
            source_lang=source_lang,
            target_lang=tgt,
            top_k=int(top_k),
            threshold=float(threshold),
        )
        save_alignment_rules(report, out_path)
        outputs.append({"target_lang": tgt, "path": str(out_path), "summary": report.get("summary", {})})

    index_path = out_dir / f"align_rules_{source_lang}_index.json"
    write_json(
        index_path,
        {
            "source_lang": source_lang,
            "targets": targets,
            "top_k": int(top_k),
            "threshold": float(threshold),
            "inp": str(segments),
            "outputs": outputs,
        },
    )
    return {"rules_outputs": outputs, "rules_index": str(index_path)}


def stage_align_embeddings(
    segments: Path,
    out_dir: Path,
    source_lang: str,
    targets: List[str],
    top_k: int,
    threshold: float,
    model_name: str,
) -> Dict[str, object]:
    safe_mkdir(out_dir)
    outputs = []
    for tgt in targets:
        out_path = out_dir / f"align_emb_{source_lang}_{tgt}.json"
        report = align_with_embeddings(
            segments,
            source_lang=source_lang,
            target_lang=tgt,
            model_name=str(model_name),
            top_k=int(top_k),
            threshold=float(threshold),
        )
        save_alignment_embed(report, out_path)
        outputs.append({"target_lang": tgt, "path": str(out_path), "summary": report.get("summary", {})})

    index_path = out_dir / f"align_emb_{source_lang}_index.json"
    write_json(
        index_path,
        {
            "source_lang": source_lang,
            "targets": targets,
            "top_k": int(top_k),
            "threshold": float(threshold),
            "model_name": str(model_name),
            "inp": str(segments),
            "outputs": outputs,
        },
    )
    return {"emb_outputs": outputs, "emb_index": str(index_path)}


def stage_hybrid_merge(
    segments: Path,
    align_dir: Path,
    out_dir: Path,
    source_lang: str,
    targets: List[str],
    top_k_keep: int,
) -> Dict[str, object]:
    safe_mkdir(out_dir)
    summaries = []
    for tgt in targets:
        emb_path = align_dir / f"align_emb_{source_lang}_{tgt}.json"
        rules_path = align_dir / f"align_rules_{source_lang}_{tgt}.json"
        if not emb_path.exists() or not rules_path.exists():
            # Si faltan, omitimos para no romper corrida completa
            continue

        out_ledger = out_dir / f"ledger_{source_lang}_{tgt}.jsonl"
        summary = merge_rules_and_embeddings(
            segments_path=segments,
            rules_report_path=rules_path,
            emb_report_path=emb_path,
            out_ledger_path=out_ledger,
            source_lang=source_lang,
            target_lang=tgt,
            top_k_keep=int(top_k_keep),
        )
        summaries.append(summary)

    summary_path = out_dir / f"hybrid_summary_{source_lang}.json"
    write_json(summary_path, {"summaries": summaries})
    return {"hybrid_summaries": summaries, "hybrid_summary_path": str(summary_path)}


def stage_harmonize(
    hybrid_dir: Path,
    out_dir: Path,
    source_lang: str,
    targets: List[str],
    dry_run: bool,
    limit_per_lang: int,
    repo_path: str,
) -> Dict[str, object]:

    safe_mkdir(out_dir)
    results = {}
    os.environ["FASTAPI_REPO_PATH"] = str(Path(repo_path))

    for tgt in targets:
        ledger = hybrid_dir / f"ledger_{source_lang}_{tgt}.jsonl"
        if not ledger.exists():
            continue

        lang_out = out_dir / f"{tgt.upper()}"
        safe_mkdir(lang_out)

        limit = None if int(limit_per_lang) <= 0 else int(limit_per_lang)
        counts = run_harmonizer_batch(
            ledger_jsonl_path=str(ledger),
            out_dir=str(lang_out),
            dry_run=bool(dry_run),
            limit=limit,
        )
        results[tgt] = {"ledger": str(ledger), "out_dir": str(lang_out), "counts": counts}

    return {"harmonize_results": results}


# -----------------------------
# Main Orchestrator
# -----------------------------

def run(config: RunConfig) -> Dict[str, object]:
    run_root = Path("data/runs") / config.run_id
    manifest_dir = run_root / "00_manifest"
    parsed_dir = run_root / "01_parsed"
    segments_dir = run_root / "02_segments"
    align_dir = run_root / "03_align"
    hybrid_dir = run_root / "04_hybrid"
    harmonize_dir = run_root / "05_harmonize"

    safe_mkdir(run_root)
    safe_mkdir(manifest_dir)
    safe_mkdir(parsed_dir)
    safe_mkdir(segments_dir)
    safe_mkdir(align_dir)
    safe_mkdir(hybrid_dir)
    safe_mkdir(harmonize_dir)

    out_manifest = manifest_dir / f"{config.repo_name}_manifest.json"
    out_parsed = parsed_dir / f"{config.repo_name}_parsed.jsonl"
    out_segments = segments_dir / f"{config.repo_name}_segments.jsonl"

    metrics: Dict[str, object] = {"run_id": config.run_id, "created_at_utc": config.created_at_utc, "stages": {}}

    # Persist run config early
    write_json(run_root / "run_config.json", asdict(config))

    steps = set(config.steps)

    if "ingest" in steps:
        metrics["stages"]["ingest"] = stage_ingest(config.repo_name, Path(config.repo_path), out_manifest)

    # If manifest not created in this run, it must exist
    if not out_manifest.exists():
        raise FileNotFoundError(f"manifest not found: {out_manifest} (run ingest or provide existing run_id)")

    if "parse" in steps:
        metrics["stages"]["parse"] = stage_parse(config.repo_name, Path(config.repo_path), out_manifest, out_parsed)

    if not out_parsed.exists():
        raise FileNotFoundError(f"parsed not found: {out_parsed} (run parse)")

    if "segment" in steps:
        metrics["stages"]["segment"] = stage_segment(out_parsed, out_segments)

    if not out_segments.exists():
        raise FileNotFoundError(f"segments not found: {out_segments} (run segment)")

    # Determine targets if "auto" was used (optional enhancement)
    targets = config.target_langs
    if targets == ["auto"]:
        langs = read_langs_from_segments(out_segments)
        src = config.canonical_lang.lower()
        targets = [l for l in langs if l != src]
        metrics["stages"]["targets_auto_detected"] = {"detected": langs, "targets": targets}

    # Align stages
    if "align" in steps:
        metrics["stages"]["align_rules"] = stage_align_rules(
            out_segments,
            align_dir,
            source_lang=config.canonical_lang.lower(),
            targets=targets,
            top_k=int(config.top_k),
            threshold=float(config.thresholds["rules"]),
        )
        metrics["stages"]["align_embeddings"] = stage_align_embeddings(
            out_segments,
            align_dir,
            source_lang=config.canonical_lang.lower(),
            targets=targets,
            top_k=int(config.top_k),
            threshold=float(config.thresholds["emb"]),
            model_name=config.emb_model_name,
        )

    # Hybrid merge (ledger creation)
    if "hybrid" in steps:
        metrics["stages"]["hybrid"] = stage_hybrid_merge(
            out_segments,
            align_dir,
            hybrid_dir,
            source_lang=config.canonical_lang.lower(),
            targets=targets,
            top_k_keep=int(config.top_k_keep),
        )


    if "LLM_API_KEY" not in os.environ and "OPENAI_API_KEY" in os.environ:
        os.environ["LLM_API_KEY"] = os.environ["OPENAI_API_KEY"]

        os.environ.setdefault("LLM_MODEL", "gpt-4o-mini")
        os.environ.setdefault("LLM_API_BASE", "https://api.openai.com/v1")
    # Harmonize (LLM calls)
    if "harmonize" in steps:
        metrics["stages"]["harmonize"] = stage_harmonize(
        hybrid_dir,
        harmonize_dir,
        source_lang=config.canonical_lang.lower(),
        targets=targets,
        dry_run=bool(config.harmonize_dry_run),
        limit_per_lang=int(config.harmonize_limit_per_lang),
        repo_path=config.repo_path,
)


    write_json(run_root / "metrics.json", metrics)
    return metrics


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="End-to-end runner for the doc harmonizer pipeline.")
    p.add_argument("--run-id", type=str, default=None, help="Run identifier (e.g., 2026-02-02_fastapi).")
    p.add_argument("--repo-name", type=str, required=True, help="Logical repo name (e.g., fastapi, freecodecamp).")
    p.add_argument("--repo-path", type=str, required=True, help="Local path to repository.")
    p.add_argument("--canonical-lang", type=str, default="en", help="Canonical language (default: en).")

    p.add_argument(
        "--targets",
        type=str,
        default="es,de,zh",
        help="Target languages comma-separated, or 'auto' to detect from segments.jsonl.",
    )

    p.add_argument("--top-k", type=int, default=3, help="Top-K candidates for aligners.")
    p.add_argument("--top-k-keep", type=int, default=3, help="Top-K keep for hybrid merge.")
    p.add_argument("--rules-threshold", type=float, default=0.80, help="Threshold for rules aligner.")
    p.add_argument("--emb-threshold", type=float, default=0.85, help="Threshold for embedding aligner.")
    p.add_argument(
        "--emb-model-name",
        type=str,
        default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        help="SentenceTransformers model name.",
    )

    p.add_argument("--dry-run", action="store_true", help="Run harmonize stage without LLM API calls.")
    p.add_argument("--harmonize-limit", type=int, default=20, help="Limit per target language (0 = all).")

    p.add_argument(
        "--steps",
        type=str,
        default="ingest,parse,segment,align,hybrid,harmonize",
        help="Comma-separated steps to execute.",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)

    run_id = args.run_id or f"{datetime.now().date().isoformat()}_{args.repo_name}"
    targets_raw = args.targets.strip().lower()
    targets = ["auto"] if targets_raw == "auto" else [t.strip().lower() for t in targets_raw.split(",") if t.strip()]

    cfg = RunConfig(
        run_id=run_id,
        created_at_utc=utc_now_iso(),
        repo_name=args.repo_name,
        repo_path=str(Path(args.repo_path)),
        canonical_lang=args.canonical_lang.strip().lower(),
        target_langs=targets,
        thresholds={"rules": float(args.rules_threshold), "emb": float(args.emb_threshold)},
        top_k=int(args.top_k),
        top_k_keep=int(args.top_k_keep),
        emb_model_name=str(args.emb_model_name),
        harmonize_dry_run=bool(args.dry_run),
        harmonize_limit_per_lang=int(args.harmonize_limit),
        steps=parse_steps(args.steps),
    )

    metrics = run(cfg)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
