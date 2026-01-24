import sys
import os
from pathlib import Path
import json
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import difflib

# Configurar rutas para encontrar el módulo harmonize
current_file = Path(__file__).resolve()
sys.path.append(str(current_file.parent.parent)) 
sys.path.append(str(current_file.parent / "pipelines"))

from harmonize import resolve_content_from_repo

# --- CONFIGURACIÓN DE RUTAS ---
# REPO_ROOT debe ser la base donde empieza 'docs'
REPO_ROOT = r"C:\Users\luzas\Documents\Thesis LLM Harmonizer\data\raw\fastapi"
AUDIT_LOG = r"C:\Users\luzas\Documents\Thesis LLM Harmonizer\out\audit_log.jsonl"
HARMONIZED_DIR = r"C:\Users\luzas\Documents\Thesis LLM Harmonizer\out\harmonized"

def evaluate():
    results = []
    if not os.path.exists(AUDIT_LOG):
        print("No se encontró el archivo de log.")
        return

    with open(AUDIT_LOG, 'r', encoding='utf-8') as f:
        for line in f:
            trace = json.loads(line)
            if trace.get('decision') != 'ACCEPT':
                continue

            art_id = trace['artifact_id']
            h_path = os.path.join(HARMONIZED_DIR, f"{art_id}.txt")

            # Validar si el archivo armonizado existe
            if not os.path.exists(h_path):
                print(f"Saltando: No existe archivo armonizado para {art_id}")
                continue

            try:
                # 1. Leer texto armonizado
                with open(h_path, 'r', encoding='utf-8') as hf:
                    harmonized_text = hf.read() # <--- AQUÍ SE DEFINE

                # 2. Resolver original usando metadatos
                ctx = trace.get('aligned_context', {})
                # Limpiamos la ruta: si viene como docs_de_docs..., la convertimos
                rel_path = ctx.get('rel_path') or art_id.split("__")[1].replace("_", "/")
                
                original_text = resolve_content_from_repo(
                    repo_root=REPO_ROOT,
                    rel_path=rel_path,
                    content_type=trace.get('artifact_type', 'segment'),
                    title=ctx.get('title'),
                    level=ctx.get('level')
                )

                if not original_text or not harmonized_text:
                    continue

                # 3. Métricas
                vec = TfidfVectorizer().fit_transform([original_text, harmonized_text])
                cos_sim = cosine_similarity(vec)[0][1]
                lev_ratio = difflib.SequenceMatcher(None, original_text, harmonized_text).ratio()

                results.append({
                    "Artifact": art_id,
                    "Similitud_Coseno": round(cos_sim, 4),
                    "Levenshtein": round(lev_ratio, 4),
                    "Cambio": "SÍ" if cos_sim < 1.0 else "NO"
                })

            except Exception as e:
                print(f"Error procesando {art_id}: {e}")

    df = pd.DataFrame(results)
    if not df.empty:
        output_csv = "analisis_tesis_final.csv"
        df.to_csv(output_csv, index=False)
        print("\n=== RESULTADOS DEL ANÁLISIS ===")
        print(df)
        print(f"\nReporte guardado en: {os.path.abspath(output_csv)}")
    else:
        print("No se procesaron datos. Verifica las rutas de REPO_ROOT y HARMONIZED_DIR.")

if __name__ == "__main__":
    evaluate()