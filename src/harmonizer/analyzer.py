import json
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def run_evaluation(audit_log_path):
    print(f"--- Iniciando evaluación de: {audit_log_path} ---")
    
    with open(audit_log_path, 'r', encoding='utf-8') as f:
        for line in f:
            trace = json.loads(line)
            if trace['decision'] == 'ACCEPT':
                # En tu trace, el hash del output está guardado
                # Para una tesis, comparamos el contenido textual real
                
                # Ejemplo de lógica para obtener los textos:
                # original = trace['original_content'] # Si decides guardarlo en el trace
                # harmonized = trace['output_hash']    # O leer el archivo de out/harmonized/
                
                print(f"Artifact: {trace['artifact_id']}")
                print(f"Latencia: {trace['latency_ms']}ms")
                print(f"Uso de tokens: {trace['usage'].get('total_tokens')}")
                print("-" * 30)

if __name__ == "__main__":
    # Ruta a tu log generado hoy
    LOG_PATH = r"C:\Users\luzas\Documents\Thesis LLM Harmonizer\out\audit_log.jsonl"
    run_evaluation(LOG_PATH)