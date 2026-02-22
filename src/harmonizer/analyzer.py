import json
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def run_evaluation(audit_log_path):
    print(f"--- Starte Auswertung von: {audit_log_path} ---")
    
    with open(audit_log_path, 'r', encoding='utf-8') as f:
        for line in f:
            trace = json.loads(line)
            if trace['decision'] == 'ACCEPT':
                # Im Trace ist der Hash des Outputs gespeichert
                # Für eine Thesis vergleichen wir den tatsächlichen Textinhalt
                
                # Beispielhafte Logik zum Abrufen der Texte:
                # original = trace['original_content']  # Falls du ihn im Trace speicherst
                # harmonized = trace['output_hash']     # Oder aus der harmonisierten Output-Datei lesen
                
                print(f"Artefakt: {trace['artifact_id']}")
                print(f"Latenz: {trace['latency_ms']}ms")
                print(f"Token-Verbrauch: {trace['usage'].get('total_tokens')}")
                print("-" * 30)

if __name__ == "__main__":
    # Pfad zum heute generierten Audit-Log
    LOG_PATH = r"C:\Users\luzas\Documents\Thesis LLM Harmonizer\out\audit_log.jsonl"
    run_evaluation(LOG_PATH)
