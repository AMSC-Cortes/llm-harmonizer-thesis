# Thesis LLM Harmonizer

MVP: documentation harmonizer for FastAPI + freeCodeCamp.


Harmonize command on Terminal
python -m harmonizer.cli harmonize `
  --ledger-path "data\runs\myrepo\04_hybrid\ledger_code_to_en.jsonl" `
  --out-dir "data\runs\myrepo\05_harmonize\CODE" `
  --no-dry-run `
  --limit 60
