import os
import json
import csv
from pathlib import Path
import difflib

# Ajusta si tu run final tiene otro nombre
RUN_ID = "2026-02-02_fastapi_final_run"
BASE = Path("data") / "runs" / RUN_ID

LEDGER = BASE / "04_hybrid" / "ledger_en_de.jsonl"
HARMONIZED_DIR = BASE / "05_harmonize" / "DE" / "harmonized"
REJECTED_DIR = BASE / "05_harmonize" / "DE" / "rejected"

OUT_DIR = BASE / "06_diffs" / "DE"
OUT_DIR.parent.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)
FASTAPI_REPO_PATH = r"C:\Users\luzas\Documents\Thesis LLM Harmonizer\data\raw\fastapi"


METRICS_CSV = BASE / "06_diffs" / "diff_metrics_de.csv"
SUMMARY_JSON = BASE / "06_diffs" / "diff_summary_de.json"

# Si ya tienes utilidades existentes, úsalo:
# from harmonizer.pipelines.harmonize import map_ledger_row_to_entry
# y/o resolver reference EN desde repo.
from harmonizer.pipelines.harmonize import map_ledger_row_to_entry


from harmonizer.pipelines.harmonize import resolve_content_from_repo

def load_segment(repo_root: str, ref: dict) -> str:
    if not repo_root or not ref or not ref.get("path"):
        return ""
    return resolve_content_from_repo(
        repo_root=repo_root,
        rel_path=ref.get("path"),
        content_type=ref.get("content_type"),
        title=ref.get("title"),
        level=ref.get("level"),
    ) or ""


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def unified_diff(a: str, b: str, fromfile: str, tofile: str) -> str:
    a_lines = a.splitlines()
    b_lines = b.splitlines()
    diff = difflib.unified_diff(a_lines, b_lines, fromfile=fromfile, tofile=tofile, lineterm="")
    return "\n".join(diff) + "\n"



def changed_lines_ratio(a: str, b: str) -> tuple[float, int, int]:
    # aprox: contamos líneas añadidas/quitadas del unified diff
    diff = unified_diff(a, b, "original", "harmonized")
    lines = diff.splitlines()
    total = max(1, len(a.splitlines()))
    changed = 0
    for ln in lines:
        if ln.startswith("+") and not ln.startswith("+++"):
            changed += 1
        elif ln.startswith("-") and not ln.startswith("---"):
            changed += 1
    return changed / total, changed, total


def write_diff_md(
    out_path: Path,
    artifact_id: str,
    original: str,
    harmonized: str,
    canonical_en: str,
    labels: dict,
    diff_text: str,
    original_lang: str = "unknown",
):
    md = []
    md.append(f"# Artifact: {artifact_id}\n")

    md.append("## Labels\n")
    for k, v in labels.items():
        md.append(f"- {k}: {v}")
    md.append("")

    # ORIGINAL (idioma dinámico)
    md.append(f"## Original ({original_lang.upper()})\n```text\n")
    md.append(original.strip() if original else "[EMPTY]")
    md.append("\n```\n")

    # HARMONIZED (siempre EN)
    md.append("## Harmonized (EN)\n```text\n")
    md.append(harmonized.strip() if harmonized else "[EMPTY]")
    md.append("\n```\n")

    # CANONICAL EN
    md.append("## Canonical English Reference\n```text\n")
    md.append(canonical_en.strip() if canonical_en else "[EMPTY]")
    md.append("\n```\n")

    # DIFF
    md.append("## Unified Diff (Original → Harmonized)\n```diff\n")
    md.append(diff_text.strip() if diff_text else "[NO DIFF]")
    md.append("\n```\n")

    out_path.write_text("\n".join(md), encoding="utf-8")



def main():
    rows_total = 0
    accepted = 0
    rejected = 0
    missing_output = 0

    metrics_rows = []
    os.environ["FASTAPI_REPO_PATH"] = FASTAPI_REPO_PATH

    print("LEDGER:", LEDGER.resolve(), "exists=", LEDGER.exists())
    print("HARMONIZED_DIR:", HARMONIZED_DIR.resolve(), "exists=", HARMONIZED_DIR.exists())
    print("REJECTED_DIR:", REJECTED_DIR.resolve(), "exists=", REJECTED_DIR.exists())

    attempted_ids = set()

    for p in HARMONIZED_DIR.glob("*"):
        if p.is_file():
            attempted_ids.add(p.stem)

    for p in REJECTED_DIR.glob("*"):
        if p.is_file():
            attempted_ids.add(p.stem)


    if HARMONIZED_DIR.exists():
        sample = list(HARMONIZED_DIR.glob("*"))[:5]
        print("Sample harmonized files:", [p.name for p in sample])


    for row in iter_jsonl(LEDGER):
        src = row.get("source") or {}
        final = row.get("final") or {}
        chosen = (final.get("chosen_target") or {})

        repo_root = os.environ.get("FASTAPI_REPO_PATH", "")

        # Canonical EN (del source)
        canonical_en = load_segment(repo_root, src) if src.get("language") == "en" else ""

        # Original DE (del chosen target)
        original = load_segment(repo_root, chosen) if chosen.get("language") == "de" else ""

        # Idioma real del original (para el título del bloque)
        original_lang = chosen.get("language", "unknown")

        rows_total += 1
        repo = (src.get("repo") or "unknown")
        path = (src.get("path") or "unknown_path")
        seg = src.get("segment_id", "na")
        src_lang = src.get("language", "unknown")
        tgt_lang = chosen.get("language", "unknown")

        artifact_id = f"{repo}__{path}__seg{seg}__{src_lang}_to_{tgt_lang}"
        artifact_id = artifact_id.replace("\\", "_").replace("/", "_").replace(" ", "_")


        if artifact_id not in attempted_ids:
            continue

        def find_output_file(base_dir: Path, artifact_id: str) -> Path | None:
            # 1) prueba extensiones comunes
            for ext in (".md", ".txt", ".text"):
                p = base_dir / f"{artifact_id}{ext}"
                if p.exists():
                    return p

            # 2) fallback: cualquier archivo que empiece por artifact_id
            matches = list(base_dir.glob(f"{artifact_id}.*"))
            if matches:
                return matches[0]

            # 3) fallback más agresivo (por si sanitizan nombres)
            # busca por substring del artifact_id (peligroso, pero útil para debug)
            # Puedes comentar esto luego.
            short = artifact_id[:120]
            matches = list(base_dir.glob(f"*{short}*"))
            if matches:
                return matches[0]

            return None


        harmonized_file = find_output_file(HARMONIZED_DIR, artifact_id)
        rejected_file = find_output_file(REJECTED_DIR, artifact_id)

        if rejected_file is not None:
            rejected += 1
            continue

        if harmonized_file is None:
            missing_output += 1
            continue

 

        accepted += 1

        
        harmonized = read_text(harmonized_file)             

        # métricas
        len_ratio = (len(harmonized) / len(original)) if len(original) > 0 else None
        delta_chars = len(harmonized) - len(original)

        ch_ratio, ch_lines, total_lines = changed_lines_ratio(original, harmonized)
        structural = ch_ratio >= 0.25
        expansion = len_ratio >= 1.15
        compression = len_ratio <= 0.85

        labels = {
            "structural": structural,
            "expansion": expansion,
            "compression": compression,
            "changed_lines_ratio": round(ch_ratio, 4),
            "len_ratio": round(len_ratio, 4) if len_ratio is not None else None
        }

        original_lang = chosen.get("language", "unknown")
        diff_text = unified_diff(original, harmonized, "original(de)", "harmonized(en)")
        out_md = OUT_DIR / f"{artifact_id}.diff.md"
        write_diff_md(out_md, artifact_id, original, harmonized, canonical_en, labels, diff_text,original_lang=original_lang,)

        metrics_rows.append({
            "artifact_id": artifact_id,
            "lang": "de",
            "len_original": len(original),
            "len_harmonized": len(harmonized),
            "len_ratio": round(len_ratio, 4),
            "delta_chars": delta_chars,
            "changed_lines": ch_lines,
            "total_lines": total_lines,
            "changed_lines_ratio": round(ch_ratio, 4),
            "structural": int(structural),
            "expansion": int(expansion),
            "compression": int(compression),
        })

    # escribir CSV
    METRICS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with METRICS_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(metrics_rows[0].keys()) if metrics_rows else ["artifact_id"])
        w.writeheader()
        for r in metrics_rows:
            w.writerow(r)

    summary = {
        "run_id": RUN_ID,
        "lang": "de",
        "ledger_rows": rows_total,
        "accepted_outputs": accepted,
        "rejected_outputs": rejected,
        "missing_outputs": missing_output,
        "diffs_written": accepted,
        "original_present": int(len(original) > 0),
        "canonical_present": int(len(canonical_en) > 0),
        "notes": [
            "Diffs generated for ACCEPT outputs only.",
            "REJECT outputs excluded from quantitative diff metrics.",
        ]
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
