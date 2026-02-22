from dotenv import load_dotenv
load_dotenv()

from harmonizer.pipelines.harmonize import run_harmonizer_batch
import os
import random
import typer
from rich import print
from harmonizer.config import settings
from pathlib import Path
from harmonizer.pipelines.ingest import ingest_repo, save_manifest
from harmonizer.pipelines.align_rules import align_with_rules, save_alignment_rules
from harmonizer.pipelines.align_embeddings import align_with_embeddings
from harmonizer.pipelines.merge_hybrid import merge_rules_and_embeddings
# Importaciones de tus pipelines
from harmonizer.pipelines.align_rules import align_with_rules, save_alignment_rules
from harmonizer.pipelines.align_embeddings import align_with_embeddings, save_alignment as save_alignment_embed
# Nota: Usamos 'as save_alignment_embed' para que coincida con el nombre que busca el comando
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
    segments_path: Path = typer.Option(..., exists=True, help="Ruta al manifest.json o segmentos.jsonl"),
    source_langs: str = typer.Option("es,zh,de", help="Idiomas origen separados por coma"),
    sample: int = typer.Option(10000, help="Cantidad de segmentos a samplear (10000 = Full Repo)"),
):
    """Alinea segmentos multilingües y genera ledgers JSONL para armonización."""
    # 1. Limpieza de la lista de idiomas
    langs = [l.strip() for l in source_langs.split(",") if l.strip()]
    
    # Definimos la ruta de salida para esta corrida de tesis
    output_dir = Path("data/runs/2026-01-24_alignment")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for lang in langs:
        typer.echo(f"\n🚀 Procesando alineación: {lang.upper()} -> EN")
        
        # 2. Motor de búsqueda semántica (Embeddings)
        report = align_with_embeddings(
            segments_path=segments_path,
            source_lang=lang, 
            target_lang="en",
            threshold=0.85
        )
        
        pairs = report.get("pairs", [])
        if not pairs:
            typer.echo(f"[yellow]⚠️ No se hallaron pares para {lang}[/yellow]")
            continue

        # 3. Lógica de Muestreo para la Tesis
        # Si el repo tiene menos de 'sample' segmentos, toma todos.
        num_to_sample = int(min(len(pairs), int(sample)))
        sampled_pairs = random.sample(pairs, num_to_sample)
        
        # 4. Guardado en formato JSONL (Una línea por objeto)
        out_path = output_dir / f"ledger_{lang}_en.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for p in sampled_pairs:
                # Usamos ensure_ascii=False para soportar Chino (zh) correctamente
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
                
        typer.echo(f"[green]✅ OK[/green] Ledger creado ({num_to_sample} pares) en: {out_path}")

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
    inp_segments: Path = typer.Option(..., exists=True, help="segments JSONL"),
    align_dir: Path = typer.Option(..., exists=True, help="Directorio 03_align"),
    out_dir: Path = typer.Option(..., help="Directorio 04_hybrid"),
    source_lang: str = typer.Option("en", help="Idioma fuente"),
    targets: str = typer.Option("auto", help="'auto' o lista"),
    top_k_keep: int = typer.Option(3, help="Top-K a conservar"),
):
    # --- BLOQUE DE LIMPIEZA ANTIE-RRORES ---
    # Limpiamos las rutas
    actual_inp = Path(str(inp_segments.default if hasattr(inp_segments, "default") else inp_segments))
    actual_align = Path(str(align_dir.default if hasattr(align_dir, "default") else align_dir))
    actual_out = Path(str(out_dir.default if hasattr(out_dir, "default") else out_dir))
    
    # !!! ESTA ES LA CLAVE PARA EL ERROR DE SLICE !!!
    # Forzamos que top_k_keep sea un entero real
    actual_top_k = int(top_k_keep.default if hasattr(top_k_keep, "default") else top_k_keep)
    
    actual_out.mkdir(parents=True, exist_ok=True)
    src_lang = str(source_lang.default if hasattr(source_lang, "default") else source_lang).strip().lower()

    # Detectar targets
    targets_raw = str(targets.default if hasattr(targets, "default") else targets)
    if targets_raw.strip().lower() == "auto":
        targets_list = []
        for p in actual_align.glob(f"align_emb_{src_lang}_*.json"):
            tgt = p.stem.split("_")[-1]
            if tgt not in {"index", src_lang, "unknown"}:
                targets_list.append(tgt)
        targets_list = sorted(set(targets_list))
    else:
        targets_list = [t.strip().lower() for t in targets_raw.split(",") if t.strip()]

    summaries = []
    for tgt in targets_list:
        emb_path = actual_align / f"align_emb_{src_lang}_{tgt}.json"
        rules_path = actual_align / f"align_rules_{src_lang}_{tgt}.json"
        
        if not emb_path.exists() or not rules_path.exists():
            continue

        out_ledger = actual_out / f"ledger_{src_lang}_{tgt}.jsonl"
        
        # Aquí usamos actual_top_k (el entero) en lugar del objeto top_k_keep
        summary = merge_rules_and_embeddings(
            segments_path=actual_inp,
            rules_report_path=rules_path,
            emb_report_path=emb_path,
            out_ledger_path=out_ledger,
            source_lang=src_lang,
            target_lang=tgt,
            top_k_keep=actual_top_k, 
        )
        typer.echo(f"[green]OK[/green] {out_ledger.name}")
        summaries.append(summary)

    # Guardar resumen
    summary_path = actual_out / f"hybrid_summary_{src_lang}.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump({"summaries": summaries}, f, indent=2, ensure_ascii=False)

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

@app.command()
def prepare_ledgers(
    # Cambiamos para que acepte muchos idiomas por defecto
    source_langs: str = typer.Option("es,de,fr,zh,ja,ko,pt,it,ru", help="Idiomas a procesar"),
    segments_path: Path = typer.Option(
        "data/runs/2026-01-20_fastapi/02_segments/fastapi_segments.jsonl", 
        help="Ruta a segmentos indexados"),
    sample: int = typer.Option(5, help="Muestra pequeña por cada idioma")
):
    """
    Genera ledgers multilingües (L -> EN) organizados por fecha y con muestreo.
    """
    # 1. Definir carpeta de la corrida (RUN)
    today = "2026-01-24" 
    run_dir = Path(f"data/runs/{today}_fastapi_to_EN/01_alignment")
    run_dir.mkdir(parents=True, exist_ok=True)

    langs = [l.strip() for l in source_langs.split(",")]
    
    for lang in langs:
        typer.echo(f"\n🚀 Iniciando alineación: {lang.upper()} -> EN")
        
        # 2. Llamar al motor de alineación (Foreign -> English)
        report = align_with_embeddings(
            segments_path=segments_path,
            source_lang=lang,
            target_lang="en",
            threshold=0.85
        )
        
        pairs = report.get("pairs", [])
        if not pairs:
            typer.echo(f"[yellow]⚠️ Advertencia:[/yellow] No se hallaron pares para {lang}")
            continue

        # 3. Muestreo aleatorio (Sampling)
        # Usamos min() por si hay menos de 20 pares encontrados
        num_to_sample = int(min(len(pairs), int(sample)))
        sampled = random.sample(pairs, num_to_sample)
        
        # 4. Guardar dentro de la carpeta organizada
        out_path = run_dir / f"ledger_{lang}_en_sampled.jsonl"
        
        with out_path.open("w", encoding="utf-8") as f:
            for p in sampled:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
                
        typer.echo(f"[green]✅ OK[/green] Ledger creado con {num_to_sample} ejemplos en: {out_path}")   

@app.command()
def run_alignment_pipeline(
    segments_path: Path = typer.Option(..., exists=True, help="Ruta al segments.jsonl"),
    out_dir: Path = typer.Option(Path("data/runs/nightly_full"), help="Carpeta de salida"),
    target_lang: str = typer.Option("en", help="Idioma destino (el estándar, ej: en)"),
    sources: str = typer.Option("es,de,zh", help="Idiomas origen a alinear")
):
    """
    PROCESO NOCTURNO: Ejecuta el flujo completo de alineación blindado contra errores de tipos.
    """
    # 1. Preparar rutas como objetos Path reales
    base_out = Path(str(out_dir))
    base_out.mkdir(parents=True, exist_ok=True)
    
    align_dir = base_out / "03_align"
    hybrid_dir = base_out / "04_hybrid"
    
    segments_path_real = Path(str(segments_path))
    sources_str = str(sources)
    target_lang_str = str(target_lang)

    typer.secho(f"\n🌙 Iniciando Pipeline: {sources_str} -> {target_lang_str.upper()}", fg=typer.colors.MAGENTA, bold=True)

    # STEP 1: REGLAS
    typer.echo("📏 Paso 1/3: Alineación por Reglas...")
    align_rules_all(
        inp=segments_path_real, 
        out_dir=align_dir, 
        source_lang=target_lang_str, 
        targets=sources_str,
        top_k=int(3),           # <--- Forzamos INT aquí
        threshold=float(0.80),  # <--- Forzamos FLOAT aquí
    )

 # STEP 2: EMBEDDINGS (Pasa todos los parámetros que la función espera)
    typer.echo("🧠 Paso 2/3: Alineación por Embeddings...")
    align_emb_all(
        inp=segments_path_real, 
        out_dir=align_dir, 
        source_lang=target_lang_str, 
        targets=sources_str,
        top_k=int(3),           # <--- Forzamos INT aquí
        threshold=float(0.85),  # <--- Forzamos FLOAT aquí
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", # PASALO MANUAL
        clean_old=True,   # PASALO MANUAL
        write_index=True  # PASALO MANUAL
    )

# STEP 3: HYBRID MERGE (Blindaje total)
    typer.echo("🧬 Paso 3/3: Fusión Híbrida y creación de Ledgers...")
    merge_hybrid_all(
        inp_segments=segments_path_real, 
        align_dir=Path(str(align_dir)), 
        out_dir=Path(str(hybrid_dir)), 
        source_lang=str(target_lang_str), 
        targets=str(sources_str),
        top_k_keep=3  # <-- Pásalo como número literal
        # Pasamos los booleanos y valores por defecto explícitamente 
        # para que Typer no meta objetos OptionInfo
        
    )
    typer.secho(f"\n✨ ¡Pipeline completado! Los ledgers están en: {hybrid_dir}", fg=typer.colors.GREEN, bold=True)

@app.command("build-ledger-code")
def build_ledger_code(
    repo: str = typer.Option(..., help="Nombre lógico del repositorio (ej: myrepo)"),
    manifest: Path = typer.Option(..., exists=True, help="Manifest JSONL (salida de ingest)"),
    out: Path = typer.Option(..., help="Salida ledger JSONL para harmonize"),
    target_lang: str = typer.Option("en", help="Idioma destino canonical"),
):
    """
    Construye un ledger mínimo (sin align/hybrid) para artefactos code_nl (.py)
    traduciendo de {es,de,zh} -> EN.
    """
    allowed = {"es", "de", "zh"}  # origenes (ajusta si quieres)
    n = 0
    out.parent.mkdir(parents=True, exist_ok=True)

    with manifest.open("r", encoding="utf-8") as f_in, out.open("w", encoding="utf-8") as f_out:
        for line in f_in:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            lang = (obj.get("language") or "").lower().strip()
            ext = (obj.get("ext") or "").lower().strip()
            doc_type = (obj.get("doc_type") or "").lower().strip()

            # Solo queremos python NL extraído (lo que marcaste como code_nl)
            if ext != ".py" or doc_type != "code_nl":
                continue
            if lang not in allowed:
                continue

            src = {
                "repo": repo,
                "path": obj["path"],
                "language": lang,
                "segment_id": 0,
                "content_type": "full_doc",
                "title": None,
                "level": None,
            }

            row = {
                "source": src,
                "final": {"chosen_target": {}},  # sin referencia EN alineada
                "target_lang": target_lang,
                "ledger_snapshot_id": "code_validation_v1",
                "constraints": {"min_length_ratio": 0.3, "max_length_ratio": 3.0},
                "terminology": {},
            }

            f_out.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1

    print(f"[green]OK[/green] ledger code->EN creado con {n} entradas en {out}")


def main():
    app()

if __name__ == "__main__":
    main()
