import json
import random
from pathlib import Path
from src.harmonizer.pipelines.align_embeddings import align_with_embeddings, save_alignment

# CONFIGURACIÓN
LANGS_TO_PROCESS = ["de", "es", "zh"]
SEGMENTS_FILE = Path("data/processed/segments.jsonl")
SAMPLE_SIZE = 20 # Cantidad de segmentos por idioma para el test inicial

def run_multilingual_alignment():
    for lang in LANGS_TO_PROCESS:
        print(f"\n🚀 Iniciando alineación: {lang.upper()} -> EN")
        
        # 1. Ejecutar alineación
        # source_lang es el extranjero, target_lang es siempre 'en'
        report = align_with_embeddings(
            segments_path=SEGMENTS_FILE,
            source_lang=lang,
            target_lang="en",
            threshold=0.85
        )
        
        pairs = report.get("pairs", [])
        print(f"✅ Se encontraron {len(pairs)} pares alineados.")
        
        if not pairs:
            continue

        # 2. Sampleo (Muestreo) para Sanity Check y ahorro de tokens
        if len(pairs) > SAMPLE_SIZE:
            sampled_pairs = random.sample(pairs, SAMPLE_SIZE)
            print(f"📊 Muestreando {SAMPLE_SIZE} segmentos para la prueba.")
        else:
            sampled_pairs = pairs
            
        # 3. Crear el Ledger específico
        ledger_data = {
            "summary": report["summary"],
            "pairs": sampled_pairs
        }
        
        out_path = Path(f"data/runs/ledger_{lang}_en_sampled.jsonl")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        
        with out_path.open("w", encoding="utf-8") as f:
            # Guardamos en el formato que espera tu harmonize.py (una línea por par)
            for pair in sampled_pairs:
                f.write(json.dumps(pair, ensure_ascii=False) + "\n")
                
        print(f"📂 Ledger generado en: {out_path}")

if __name__ == "__main__":
    run_multilingual_alignment()