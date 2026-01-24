from dotenv import load_dotenv
load_dotenv()

from harmonizer.pipelines.harmonize import run_harmonizer_batch
import os
import typer
from rich import print
from harmonizer.config import settings
from pathlib import Path
from harmonizer.pipelines.ingest import ingest_repo, save_manifest
from harmonizer.pipelines.align_rules import align_with_rules, save_alignment_rules
from harmonizer.pipelines.merge_hybrid import merge_rules_and_embeddings
from typing import List, Optional
import json


app = typer.Typer(no_args_is_help=True)

@app.callback()
def cli():
    """CLI for doc-harmonizer."""
    # Este callback fuerza a Typer a comportarse como grupo de comandos.
    pass

@app.command()
def smoke():
    """Smoke test: confirma que el entorno y el CLI funcionan."""
    print(f"OK - {settings.project_name} CLI is running")

@app.command()
def ingest(
    repo: str = typer.Option(..., help="Nombre lógico del repositorio"),
    path: Path = typer.Option(..., exists=True, help="Ruta al repo local"),
    out: Path = typer.Option(..., help="Ruta del archivo JSON de salida"),
):
    """Ingesta un repositorio y genera un manifest JSON."""
    artifacts = ingest_repo(repo, path)
    save_manifest(artifacts, out)
    print(f"[green]OK[/green] - {len(artifacts)} archivos procesados")   

from harmonizer.pipelines.parse_docs import parse_from_manifest

@app.command()
def parse(
    repo: str = typer.Option(..., help="Nombre lógico del repositorio"),
    repo_path: Path = typer.Option(..., exists=True, help="Ruta local del repo"),
    manifest: Path = typer.Option(..., exists=True, help="Ruta al manifest JSON"),
    out: Path = typer.Option(..., help="Salida JSONL con parsing estructural"),
):
    """Parsea docs desde un manifest y genera JSONL estructural."""
    n = parse_from_manifest(manifest, repo_path, out)
    print(f"[green]OK[/green] - {n} documentos parseados (md/mdx/rst)")

from harmonizer.pipelines.segment_docs import segment_from_parsed

@app.command()
def segment(
    inp: Path = typer.Option(..., exists=True, help="Entrada JSONL parseada"),
    out: Path = typer.Option(..., help="Salida JSONL segmentada"),
):
    """Segmenta documentos parseados en unidades semánticas."""
    n = segment_from_parsed(inp, out)
    print(f"[green]OK[/green] - {n} segmentos generados")

from harmonizer.pipelines.align_segments import align_segments, save_alignment

@app.command()
def align(
    inp: Path = typer.Option(..., exists=True, help="Entrada JSONL segmentada"),
    out: Path = typer.Option(..., help="Salida JSON con pares alineados"),
    source_lang: str = typer.Option("en", help="Idioma fuente"),
    target_langs: str = typer.Option("es,de", help="Idiomas objetivo separados por coma"),
):
    """Alinea segmentos multilingües por ruta+título+nivel (baseline determinista)."""
    langs = [x.strip() for x in target_langs.split(",") if x.strip()]
    report = align_segments(inp, source_lang=source_lang, target_langs=langs)
    save_alignment(report, out)
    print("[green]OK[/green] - alignment generado")

from harmonizer.pipelines.align_embeddings import align_with_embeddings, save_alignment as save_alignment_embed

@app.command("align-emb")
def align_emb(
    inp: Path = typer.Option(..., exists=True, help="Entrada JSONL segmentada"),
    out: Path = typer.Option(..., help="Salida JSON con pares alineados (embeddings)"),
    source_lang: str = typer.Option("en", help="Idioma fuente"),
    target_lang: str = typer.Option("de", help="Idioma destino"),
    top_k: int = typer.Option(3, help="Top-K candidatos por segmento fuente"),
    threshold: float = typer.Option(0.65, help="Umbral de similitud coseno"),
):
    """Alinea segmentos usando embeddings multilingües (SentenceTransformers)."""
    report = align_with_embeddings(inp, source_lang=source_lang, target_lang=target_lang, top_k=top_k, threshold=threshold)
    save_alignment_embed(report, out)
    print("[green]OK[/green] - alignment (embeddings) generado")

@app.command("align-emb-all")
def align_emb_all(
    inp: Path = typer.Option(..., exists=True, help="Entrada JSONL segmentada"),
    out_dir: Path = typer.Option(..., help="Directorio de salida (03_align)"),
    source_lang: str = typer.Option("en", help="Idioma fuente (canonical)"),
    targets: str = typer.Option(
        "auto",
        help="Idiomas destino separados por coma (ej: de,es,fr) o 'auto' para detectarlos del JSONL",
    ),
    top_k: int = typer.Option(3, help="Top-K candidatos por segmento fuente"),
    threshold: float = typer.Option(0.80, help="Umbral de similitud coseno"),
    model_name: str = typer.Option(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        help="Modelo SentenceTransformers multilingüe",
    ),
    clean_old: bool = typer.Option(
        True,
        help="Borrar outputs previos align_emb_{src}_{tgt}.json dentro de out_dir antes de correr",
    ),
    write_index: bool = typer.Option(
        True,
        help="Escribir un index JSON con los outputs generados",
    ),
):
    """
    Genera alineamientos por embeddings para múltiples idiomas destino:
      out_dir/align_emb_{source_lang}_{target}.json

    targets:
      - 'auto': detecta idiomas presentes en inp (campo 'language')
      - lista: 'de,es,fr,...'
    """

    src = source_lang.strip().lower()
    out_dir.mkdir(parents=True, exist_ok=True)

    # (A) Clean old outputs (si el usuario quiere borrar lo viejo)
    if clean_old:
        deleted = 0
        for p in out_dir.glob(f"align_emb_{src}_*.json"):
            # evita borrar el index si existe
            if p.name.endswith("_index.json"):
                continue
            try:
                p.unlink()
                deleted += 1
            except Exception:
                pass
        if deleted:
            typer.echo(f"[yellow]CLEAN[/yellow] borrados {deleted} archivos align_emb_{src}_*.json en {out_dir}")

    # (B) Determinar targets
    if targets.strip().lower() == "auto":
        langs.discard("unknown")
        langs: Set[str] = set()
        # Leemos el JSONL una vez y recolectamos idiomas presentes
        with inp.open("r", encoding="utf-8") as f:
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

        if src not in langs:
            typer.echo(
                f"[red]WARN[/red] source_lang='{src}' no aparece en inp. "
                f"Idiomas detectados: {sorted(langs)}"
            )

        target_list = sorted([l for l in langs if l and l != src])

        if not target_list:
            raise typer.BadParameter(
                f"No se detectaron idiomas destino en inp (distintos de '{src}')."
            )

        typer.echo(f"[cyan]AUTO[/cyan] targets detectados: {', '.join(target_list)}")

    else:
        target_list = [t.strip().lower() for t in targets.split(",") if t.strip()]
        target_list = [t for t in target_list if t != src]
        if not target_list:
            raise typer.BadParameter("No hay idiomas destino válidos en --targets.")

    # (C) Correr alineamiento por cada target
    outputs: List[Dict[str, Any]] = []
    for tgt in target_list:
        out_path = out_dir / f"align_emb_{src}_{tgt}.json"

        report = align_with_embeddings(
            inp,
            source_lang=src,
            target_lang=tgt,
            model_name=model_name,
            top_k=top_k,
            threshold=threshold,
        )
        save_alignment_embed(report, out_path)

        typer.echo(f"[green]OK[/green] {out_path.name}")
        outputs.append(
            {
                "target_lang": tgt,
                "path": str(out_path),
                "summary": report.get("summary", {}),
            }
        )

    # (D) Index para trazabilidad
    if write_index:
        index_path = out_dir / f"align_emb_{src}_index.json"
        with index_path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "source_lang": src,
                    "targets": target_list,
                    "top_k": top_k,
                    "threshold": threshold,
                    "model_name": model_name,
                    "inp": str(inp),
                    "outputs": outputs,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )
        typer.echo(f"[cyan]INDEX[/cyan] {index_path}")

@app.command("align-rules-all")
def align_rules_all(
    inp: Path = typer.Option(..., exists=True, help="Entrada JSONL segmentada"),
    out_dir: Path = typer.Option(..., help="Directorio de salida (03_align)"),
    source_lang: str = typer.Option("en", help="Idioma fuente (canonical)"),
    targets: str = typer.Option("auto", help="'auto' o lista de idiomas separados por coma"),
    top_k: int = typer.Option(3, help="Top-K candidatos por segmento fuente"),
    threshold: float = typer.Option(0.80, help="Umbral de score para rules"),
    clean_old: bool = typer.Option(True, help="Borrar outputs previos align_rules_{src}_{tgt}.json dentro de out_dir"),
    write_index: bool = typer.Option(True, help="Escribir un index JSON con los outputs generados"),
):
    """
    Genera alineamientos por reglas determinísticas para múltiples idiomas destino:
      out_dir/align_rules_{source_lang}_{target}.json
    """
    src = source_lang.strip().lower()
    out_dir.mkdir(parents=True, exist_ok=True)

    if clean_old:
        deleted = 0
        for p in out_dir.glob(f"align_rules_{src}_*.json"):
            if p.name.endswith("_index.json"):
                continue
            try:
                p.unlink()
                deleted += 1
            except Exception:
                pass
        if deleted:
            typer.echo(f"[yellow]CLEAN[/yellow] borrados {deleted} archivos align_rules_{src}_*.json en {out_dir}")

    # targets auto
    if targets.strip().lower() == "auto":
        langs = set()
        with inp.open("r", encoding="utf-8") as f:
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

        # excluir unknown
        langs.discard("unknown")
        langs.discard("")
        target_list = sorted([l for l in langs if l != src])

        if not target_list:
            raise typer.BadParameter(f"No se detectaron targets distintos de '{src}' en inp.")
        typer.echo(f"[cyan]AUTO[/cyan] targets detectados: {', '.join(target_list)}")
    else:
        target_list = [t.strip().lower() for t in targets.split(",") if t.strip()]
        target_list = [t for t in target_list if t != src and t != "unknown"]
        if not target_list:
            raise typer.BadParameter("No hay targets válidos en --targets.")

    outputs = []
    for tgt in target_list:
        out_path = out_dir / f"align_rules_{src}_{tgt}.json"
        report = align_with_rules(
            inp,
            source_lang=src,
            target_lang=tgt,
            top_k=top_k,
            threshold=threshold,
        )
        save_alignment_rules(report, out_path)
        typer.echo(f"[green]OK[/green] {out_path.name}")
        outputs.append({"target_lang": tgt, "path": str(out_path), "summary": report.get("summary", {})})

    if write_index:
        index_path = out_dir / f"align_rules_{src}_index.json"
        with index_path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "source_lang": src,
                    "targets": target_list,
                    "top_k": top_k,
                    "threshold": threshold,
                    "inp": str(inp),
                    "outputs": outputs,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )
        typer.echo(f"[cyan]INDEX[/cyan] {index_path}")

@app.command("merge-hybrid-all")
def merge_hybrid_all(
    inp_segments: Path = typer.Option(..., exists=True, help="segments JSONL (solo para trazabilidad)"),
    align_dir: Path = typer.Option(..., exists=True, help="Directorio 03_align con align_emb y align_rules"),
    out_dir: Path = typer.Option(..., help="Directorio 04_hybrid"),
    source_lang: str = typer.Option("en", help="Idioma fuente"),
    targets: str = typer.Option("auto", help="'auto' o lista separada por coma"),
    top_k_keep: int = typer.Option(3, help="Top-K a conservar en el ledger"),
):
    out_dir.mkdir(parents=True, exist_ok=True)

    # Detectar targets a partir de archivos existentes (más confiable que leer JSONL otra vez)
    if targets.strip().lower() == "auto":
        targets_list = []
        for p in align_dir.glob(f"align_emb_{source_lang}_*.json"):
            name = p.stem  # align_emb_en_de
            tgt = name.split("_")[-1]
            if tgt in {"index", source_lang, "unknown"}:
                continue
            if tgt != source_lang and tgt != "index":
                targets_list.append(tgt)
        targets_list = sorted(set(targets_list))
        if not targets_list:
            raise typer.BadParameter("No se detectaron align_emb para targets en align_dir.")
        typer.echo(f"[cyan]AUTO[/cyan] targets: {', '.join(targets_list)}")
    else:
        targets_list = [t.strip().lower() for t in targets.split(",") if t.strip()]

    summaries = []
    for tgt in targets_list:
        emb_path = align_dir / f"align_emb_{source_lang}_{tgt}.json"
        rules_path = align_dir / f"align_rules_{source_lang}_{tgt}.json"
        if not emb_path.exists():
            typer.echo(f"[yellow]SKIP[/yellow] falta {emb_path.name}")
            continue
        if not rules_path.exists():
            typer.echo(f"[yellow]SKIP[/yellow] falta {rules_path.name}")
            continue

        out_ledger = out_dir / f"ledger_{source_lang}_{tgt}.jsonl"
        summary = merge_rules_and_embeddings(
            segments_path=inp_segments,
            rules_report_path=rules_path,
            emb_report_path=emb_path,
            out_ledger_path=out_ledger,
            source_lang=source_lang,
            target_lang=tgt,
            top_k_keep=top_k_keep,
        )
        typer.echo(f"[green]OK[/green] {out_ledger.name}")
        summaries.append(summary)

    # resumen global
    summary_path = out_dir / f"hybrid_summary_{source_lang}.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump({"summaries": summaries}, f, indent=2, ensure_ascii=False)
    typer.echo(f"[cyan]SUMMARY[/cyan] {summary_path}")

@app.command()
def harmonize(
    ledger_path: str = typer.Option(None, help="Path to ledger .jsonl"),
    out_dir: str = typer.Option(None, help="Output directory"),
    dry_run: bool = typer.Option(True, help="Run without calling the LLM API"),
    limit: int = typer.Option(0, help="Process only first N entries (0 = all)"),
):
    ledger_path = ledger_path or os.environ.get("LEDGER_JSONL_PATH", "")
    out_dir = out_dir or os.environ.get("OUT_DIR", "out")

    if not ledger_path:
        raise typer.BadParameter("ledger_path is required (or set LEDGER_JSONL_PATH in .env).")

    n = None if limit == 0 else limit
    counts = run_harmonizer_batch(ledger_jsonl_path=ledger_path, out_dir=out_dir, dry_run=dry_run, limit=n)
    print(counts)


def main():
    app()

if __name__ == "__main__":
    main()
