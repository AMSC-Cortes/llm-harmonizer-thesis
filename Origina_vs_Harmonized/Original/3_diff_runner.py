import os
import json
import csv
from pathlib import Path
import difflib
from typing import Optional, Dict, Any, List
import re
from rapidfuzz.distance import Levenshtein


from harmonizer.pipelines.harmonize import resolve_content_from_repo

# =========================
# CONFIG (EDIT THESE TWO)
# =========================
RUN_ID = "2026-02-03_fastapi_langfiltered"

# Ruta al repo clonado (raw fastapi) para poder extraer segmentos
FASTAPI_REPO_PATH = r"C:\Users\luzas\Documents\Thesis LLM Harmonizer\data\raw\fastapi"

# =========================
# GRADING THRESHOLDS
# =========================
TH_LEV_CH_PASS = 0.75  # Levenshtein similarity (0..100)
TH_LEV_CH_WARN = 0.55

TH_BACKTICK_PASS = 0.80
TH_BACKTICK_WARN = 0.60

TH_TECHTOK_PASS = 0.80
TH_TECHTOK_WARN = 0.60

# Hard requirements for structure
REQ_ANCHOR = 1.0
REQ_INCLUDE = 1.0


# Idiomas target a procesar
TARGETS = ["es", "de", "zh"]

# =========================
# PATHS
# =========================
BASE = Path("data") / "runs" / RUN_ID
HYBRID_DIR = BASE / "04_hybrid"
HARMONIZE_DIR = BASE / "05_harmonize"
DIFF_DIR = BASE / "06_diffs"

METRICS_CSV = DIFF_DIR / "diff_metrics.csv"
SUMMARY_JSON = DIFF_DIR / "diff_summary.json"


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def load_segment(repo_root: str, ref: Dict[str, Any]) -> str:
    if not repo_root or not ref or not ref.get("path"):
        return ""
    return resolve_content_from_repo(
        repo_root=repo_root,
        rel_path=ref.get("path"),
        content_type=ref.get("content_type"),
        title=ref.get("title"),
        level=ref.get("level"),
    ) or ""

def _token_set(s: str) -> set:
    # tokens técnicos: letras, números, _, #, -
    return set(re.findall(r"[A-Za-z0-9_#-]+", (s or "").lower()))

def jaccard_tokens(a: str, b: str) -> float:
    A = _token_set(a)
    B = _token_set(b)
    if not A and not B:
        return 1.0
    return len(A & B) / max(1, len(A | B))

def extract_backticks(s: str) -> set:
    # contenido entre `...`
    return set(re.findall(r"`([^`]+)`", s or ""))

def backtick_preservation(src: str, out: str) -> float:
    S = extract_backticks(src)
    O = extract_backticks(out)
    if not S:
        return 1.0
    return len(S & O) / max(1, len(S))

def extract_anchors(s: str) -> set:
    # { #anchor-name }
    return set(re.findall(r"\{\s*#([A-Za-z0-9_-]+)\s*\}", s or ""))

def anchor_preservation(src: str, out: str) -> float:
    S = extract_anchors(src)
    O = extract_anchors(out)
    if not S:
        return 1.0
    return len(S & O) / max(1, len(S))

def extract_includes(s: str) -> set:
    # { * path * } / {* path *} estilo FastAPI
    return set(re.findall(r"\{\*\s*([^*]+?)\s*\*\}", s or ""))

def include_preservation(src: str, out: str) -> float:
    S = extract_includes(src)
    O = extract_includes(out)
    if not S:
        return 1.0
    return len(S & O) / max(1, len(S))

def heading_count(s: str) -> int:
    # cuenta líneas que empiezan con #..######
    return len(re.findall(r"^#{1,6}\s+", s or "", flags=re.M))

def extract_urls(s: str) -> set:
    # simple URL extractor
    return set(re.findall(r"https?://[^\s)>\]]+", s or ""))

def url_preservation(src: str, out: str) -> float:
    S = extract_urls(src)
    O = extract_urls(out)
    if not S:
        return 1.0
    return len(S & O) / max(1, len(S))

def extract_tech_tokens(s: str) -> set:
    """
    Heurística: tokens técnicos típicos en docs:
    - snake_case: foo_bar, response_model
    - CamelCase: OAuth2PasswordBearer, BaseModel
    - ALLCAPS acronyms: HTTP, JSON, OAuth2 (captura parcial)
    - paths: /docs, /items/{id}
    - header-ish: X-Request-ID (capturado por tokens con '-')
    """
    s = s or ""
    toks = set()

    # snake_case
    toks |= set(re.findall(r"\b[a-z]+_[a-z0-9_]+\b", s))

    # CamelCase / PascalCase (mínimo 2 “humps”)
    toks |= set(re.findall(r"\b[A-Z][a-z0-9]+(?:[A-Z][A-Za-z0-9]+)+\b", s))

    # ALLCAPS acronyms (2+)
    toks |= set(re.findall(r"\b[A-Z]{2,}\b", s))

    # paths
    toks |= set(re.findall(r"(?<!\w)/(?:[A-Za-z0-9._~!$&'()*+,;=:@%-]+/)*[A-Za-z0-9._~!$&'()*+,;=:@%-]*", s))

    # header-ish tokens with hyphens (simple)
    toks |= set(re.findall(r"\b[A-Za-z]+(?:-[A-Za-z0-9]+){1,}\b", s))

    # filter noise (muy cortos)
    toks = {t for t in toks if len(t) >= 3}

    return toks

def tech_token_preservation(src: str, out: str) -> float:
    S = extract_tech_tokens(src)
    O = extract_tech_tokens(out)
    if not S:
        return 1.0
    return len(S & O) / max(1, len(S))

def codeblock_fence_count(s: str) -> int:
    # cuenta fences ``` (cada aparición)
    return len(re.findall(r"```", s or ""))

def codeblock_preservation(src: str, out: str) -> float:
    # comparación por conteo (si hay 0 en src, score 1.0)
    a = codeblock_fence_count(src)
    b = codeblock_fence_count(out)
    if a == 0:
        return 1.0
    # penaliza diferencias: 1.0 si igual, baja según distancia
    return max(0.0, 1.0 - (abs(a - b) / max(1, a)))


def unified_diff(a: str, b: str, fromfile: str, tofile: str) -> str:
    # keepends=False + lineterm="" => evita líneas pegadas
    a_lines = a.splitlines()
    b_lines = b.splitlines()
    diff = difflib.unified_diff(
        a_lines, b_lines, fromfile=fromfile, tofile=tofile, lineterm=""
    )
    return "\n".join(diff) + "\n"


def changed_lines_ratio(a: str, b: str) -> tuple[float, int, int]:
    # Aproximación: cuenta líneas +/-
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


def find_output_file(base_dir: Path, artifact_id: str) -> Optional[Path]:
    # 1) extensiones comunes
    for ext in (".md", ".txt", ".text"):
        p = base_dir / f"{artifact_id}{ext}"
        if p.exists():
            return p

    # 2) cualquier extensión
    matches = list(base_dir.glob(f"{artifact_id}.*"))
    if matches:
        return matches[0]

    # 3) fallback agresivo para debug (puedes quitar luego)
    short = artifact_id[:120]
    matches = list(base_dir.glob(f"*{short}*"))
    if matches:
        return matches[0]

    return None


def build_artifact_id(row: Dict[str, Any]) -> str:
    src = row.get("source") or {}
    final = row.get("final") or {}
    chosen = (final.get("chosen_target") or {})

    repo = src.get("repo") or "unknown"
    path = src.get("path") or "unknown_path"
    seg = src.get("segment_id", "na")
    src_lang = src.get("language", "unknown")
    tgt_lang = chosen.get("language", "unknown")

    artifact_id = f"{repo}__{path}__seg{seg}__{src_lang}_to_{tgt_lang}"
    artifact_id = artifact_id.replace("\\", "_").replace("/", "_").replace(" ", "_")
    return artifact_id


def write_diff_md(
    out_path: Path,
    artifact_id: str,
    original: str,
    harmonized: str,
    canonical_en: str,
    labels: Dict[str, Any],
    diff_text: str,
    original_lang: str,
):
    md: List[str] = []
    md.append(f"# Artifact: {artifact_id}\n")

    md.append("## Labels\n")
    for k, v in labels.items():
        md.append(f"- {k}: {v}")
    md.append("")

    md.append(f"## Original ({original_lang.upper()})\n```text\n")
    md.append(original.strip() if original else "[EMPTY]")
    md.append("\n```\n")

    md.append("## Harmonized (EN)\n```text\n")
    md.append(harmonized.strip() if harmonized else "[EMPTY]")
    md.append("\n```\n")

    md.append("## Canonical English Reference\n```text\n")
    md.append(canonical_en.strip() if canonical_en else "[EMPTY]")
    md.append("\n```\n")

    md.append("## Unified Diff (Original → Harmonized)\n```diff\n")
    md.append(diff_text.strip() if diff_text else "[NO DIFF]")
    md.append("\n```\n")

    out_path.write_text("\n".join(md), encoding="utf-8")


def main():
    # Ensure repo path available for resolve_content_from_repo
    os.environ["FASTAPI_REPO_PATH"] = FASTAPI_REPO_PATH

    DIFF_DIR.mkdir(parents=True, exist_ok=True)

    all_metrics: List[Dict[str, Any]] = []
    summary: Dict[str, Any] = {"run_id": RUN_ID, "languages": {}}

    for lang in TARGETS:
        ledger_path = HYBRID_DIR / f"ledger_en_{lang}.jsonl"
        if not ledger_path.exists():
            print(f"[WARN] Missing ledger: {ledger_path}")
            continue

        harmonized_dir = HARMONIZE_DIR / lang.upper() / "harmonized"
        rejected_dir = HARMONIZE_DIR / lang.upper() / "rejected"

        out_lang_dir = DIFF_DIR / lang.upper()
        out_lang_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n=== DIFF RUN: {lang.upper()} ===")
        print("LEDGER:", ledger_path.resolve(), "exists=", ledger_path.exists())
        print("HARMONIZED_DIR:", harmonized_dir.resolve(), "exists=", harmonized_dir.exists())
        print("REJECTED_DIR:", rejected_dir.resolve(), "exists=", rejected_dir.exists())

        # Build attempted ids from disk
        attempted_ids = set()
        if harmonized_dir.exists():
            for p in harmonized_dir.glob("*"):
                if p.is_file():
                    attempted_ids.add(p.stem)
        if rejected_dir.exists():
            for p in rejected_dir.glob("*"):
                if p.is_file():
                    attempted_ids.add(p.stem)

        # Diagnostic sample
        if harmonized_dir.exists():
            sample = list(harmonized_dir.glob("*"))[:5]
            print("Sample harmonized files:", [p.name for p in sample])

        rows_total = 0
        attempted = len(attempted_ids)
        accepted = 0
        rejected = 0
        missing = 0
        grade_counts = {"PASS": 0, "WARN": 0, "FAIL": 0}


        for row in iter_jsonl(ledger_path):
            rows_total += 1

            artifact_id = build_artifact_id(row)
            if artifact_id not in attempted_ids:
                continue

            src = row.get("source") or {}
            final = row.get("final") or {}
            chosen = (final.get("chosen_target") or {})

            # Canonical EN from source (expected language en)
            canonical_en = load_segment(FASTAPI_REPO_PATH, src) if src.get("language") == "en" else ""

            # Original from chosen_target (expected language == lang)
            original = load_segment(FASTAPI_REPO_PATH, chosen) if chosen.get("language") == lang else ""
            original_lang = chosen.get("language", "unknown")

            harmonized_file = find_output_file(harmonized_dir, artifact_id)
            rejected_file = find_output_file(rejected_dir, artifact_id)

            if rejected_file is not None:
                rejected += 1
                continue

            if harmonized_file is None:
                missing += 1
                continue

            harmonized = read_text(harmonized_file)
            accepted += 1

            # Metrics (safe guards)
            len_original = len(original)
            len_harmonized = len(harmonized)
            len_ratio = (len_harmonized / len_original) if len_original > 0 else None
            delta_chars = len_harmonized - len_original

            ch_ratio, ch_lines, total_lines = changed_lines_ratio(original, harmonized)
            structural = ch_ratio >= 0.25
            expansion = (len_ratio is not None and len_ratio >= 1.15)
            compression = (len_ratio is not None and len_ratio <= 0.85)

            # --- Extra metrics ---
            
            lev_oh = (
                Levenshtein.normalized_similarity(original, harmonized)
                if original and harmonized
                else ""
            )

            lev_ch = (
                Levenshtein.normalized_similarity(canonical_en, harmonized)
                if canonical_en and harmonized
                else ""
            )

            jacc_ch = jaccard_tokens(canonical_en, harmonized) if canonical_en else ""

            bt_pres = backtick_preservation(original, harmonized)
            anch_pres = anchor_preservation(original, harmonized)
            inc_pres = include_preservation(original, harmonized)

            h_delta = heading_count(harmonized) - heading_count(original)
            tech_pres = tech_token_preservation(original, harmonized)
            cb_pres = codeblock_preservation(original, harmonized)
            u_pres = url_preservation(original, harmonized)
            
      


            flags = []

            # Structural hard gates (si rompes estructura, no pasa)
            if anch_pres < REQ_ANCHOR:
                flags.append("anchor_changed")
            if inc_pres < REQ_INCLUDE:
                flags.append("include_changed")

            # Missing context gates (no es "fail", pero lo marcamos)
            if len(original) == 0:
                flags.append("original_empty")
            if len(canonical_en) == 0:
                flags.append("canonical_empty")

            # Quality indicators (alineación con canonical y preservación técnica)
            # lev_ch está en 0..100 o ""
            lev_ch_val = float(lev_ch) if lev_ch != "" else None
            if lev_ch_val is not None and lev_ch_val > 1.0:
                lev_ch_val = lev_ch_val / 100.0


            def _bucket(value, pass_th, warn_th, name):
                if value is None:
                    flags.append(f"{name}_missing")
                    return "WARN"
                if value >= pass_th:
                    return "PASS"
                if value >= warn_th:
                    return "WARN"
                flags.append(f"{name}_low")
                return "FAIL"

            b_lev = _bucket(lev_ch_val, TH_LEV_CH_PASS, TH_LEV_CH_WARN, "lev_ch")
            b_bt = _bucket(bt_pres, TH_BACKTICK_PASS, TH_BACKTICK_WARN, "backtick_pres")
            b_tt = _bucket(tech_pres, TH_TECHTOK_PASS, TH_TECHTOK_WARN, "tech_token_pres")

            # Grade aggregation
            # - FAIL si hay gates estructurales o cualquiera de los buckets FAIL
            # - WARN si alguno WARN y ninguno FAIL
            # - PASS si todos PASS
            if "anchor_changed" in flags or "include_changed" in flags or "lev_ch_low" in flags or "backtick_pres_low" in flags or "tech_token_pres_low" in flags:
                grade = "FAIL"
            elif b_lev == "WARN" or b_bt == "WARN" or b_tt == "WARN" or "original_empty" in flags or "canonical_empty" in flags:
                grade = "WARN"
            else:
                grade = "PASS"

            notes_flags = "|".join(flags) if flags else ""

            grade_counts[grade] += 1




            labels = {
                "structural": structural,
                "expansion": expansion,
                "compression": compression,
                "changed_lines_ratio": round(ch_ratio, 4),
                "len_ratio": round(len_ratio, 4) if len_ratio is not None else None,
                "original_present": bool(len_original > 0),
                "canonical_present": bool(len(canonical_en) > 0),
                "lev_oh": round(lev_oh, 2) if lev_oh != "" else None,
                "lev_ch": round(lev_ch, 2) if lev_ch != "" else None,
                "jaccard_ch": round(jacc_ch, 4) if canonical_en else None,
                "backtick_pres": round(bt_pres, 4),
                "anchor_pres": round(anch_pres, 4),
                "include_pres": round(inc_pres, 4),
                "heading_delta": h_delta,
                "tech_token_pres": round(tech_pres, 4),
                "codeblock_pres": round(cb_pres, 4),
                "url_pres": round(u_pres, 4),
                "grade": grade,
                "notes_flags": notes_flags,


            }

            diff_text = unified_diff(original, harmonized, f"original({lang})", "harmonized(en)")
            out_md = out_lang_dir / f"{artifact_id}.diff.md"
            write_diff_md(
                out_md,
                artifact_id,
                original,
                harmonized,
                canonical_en,
                labels,
                diff_text,
                original_lang=original_lang,
            )

            all_metrics.append({
                "artifact_id": artifact_id,
                "lang": lang,
                "len_original": len_original,
                "len_harmonized": len_harmonized,
                "len_ratio": round(len_ratio, 4) if len_ratio is not None else "",
                "delta_chars": delta_chars,
                "changed_lines": ch_lines,
                "total_lines": total_lines,
                "changed_lines_ratio": round(ch_ratio, 4),
                "structural": int(structural),
                "expansion": int(expansion),
                "compression": int(compression),
                "original_present": int(len_original > 0),
                "canonical_present": int(len(canonical_en) > 0),
                "harmonized_file": str(harmonized_file),
                "lev_oh": round(lev_oh, 2) if lev_oh != "" else "",
                "lev_ch": round(lev_ch, 2) if lev_ch != "" else "",
                "jaccard_ch": round(jacc_ch, 4) if canonical_en else "",
                "backtick_pres": round(bt_pres, 4),
                "anchor_pres": round(anch_pres, 4),
                "include_pres": round(inc_pres, 4),
                "heading_delta": h_delta,
                "tech_token_pres": round(tech_pres, 4),
                "codeblock_pres": round(cb_pres, 4),
                "url_pres": round(u_pres, 4),
                "grade": grade,
                "notes_flags": notes_flags,


            })

       

        summary["languages"][lang] = {
            "ledger_rows": rows_total,
            "attempted_outputs": attempted,
            "accepted_outputs": accepted,
            "rejected_outputs": rejected,
            "missing_outputs": missing,
            "diffs_written": accepted,
            "grades": grade_counts,
            "notes": [
                "Diffs generated for ACCEPT outputs only.",
                "REJECT outputs excluded from quantitative diff metrics.",
                "Original loaded from chosen_target; canonical EN loaded from source.",
            ],
        }

        print(json.dumps(summary["languages"][lang], indent=2, ensure_ascii=False))

    # Write global CSV
    if all_metrics:
        METRICS_CSV.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(all_metrics[0].keys())
        with METRICS_CSV.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in all_metrics:
                w.writerow(r)
    else:
        # still write header-only file
        with METRICS_CSV.open("w", newline="", encoding="utf-8") as f:
            f.write("artifact_id,lang\n")

    # Write summary
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== WROTE ===")
    print("CSV:", METRICS_CSV.resolve())
    print("SUMMARY:", SUMMARY_JSON.resolve())


if __name__ == "__main__":
    main()
