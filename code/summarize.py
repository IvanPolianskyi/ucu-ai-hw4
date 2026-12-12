from pathlib import Path
import json
from run import OUT, save_csv, split

rows = []
for path in sorted(OUT.glob("**/val/metrics.json")):
    metrics = json.loads(path.read_text())
    rows.append(dict(run=path.parent.parent.relative_to(OUT).as_posix(),
                     correct=metrics["correct"], total=metrics["total"], accuracy=metrics["accuracy"],
                     invalid=metrics["errors"].get("invalid",0), listed_error=metrics["errors"].get("listed_error",0)))
if rows:
    save_csv(OUT/"comparison.csv", sorted(rows, key=lambda r:-r["accuracy"]),
             ["run","correct","total","accuracy","invalid","listed_error"])

adapter = OUT/"mamay-lora"/"adapter"
score_path = adapter.parent/"val"/"metrics.json"
if score_path.exists() and (adapter/"adapter_model.safetensors").exists():
    score = json.loads(score_path.read_text())
    fit, val = split()
    (adapter/"README.md").write_text(f"""---
base_model: INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0
library_name: peft
language:
- uk
license: gemma
---

# MamayLM LoRA for Ukrainian school mathematics

The adapter uses the official UCU AI 2026 Homework 4 training split. It was trained on {len(fit)} question–answer pairs. No synthetic examples or test rows were used. The target is the canonical numeric answer prefixed with «Відповідь:». Prompt tokens are masked in the training loss.

QLoRA uses NF4 with double quantization. Rank 8 adapters target query and value projections of language attention, with alpha 16 and dropout 0.05. SFT runs for one epoch at a learning rate of 0.0001 with an effective batch size of 8 and seed 42. The held-out split is determined by ID hash within skill, with duplicate validation questions removed from training.

Greedy validation exact match: {score['correct']}/{score['total']} ({score['accuracy']:.2%}). Fraction and decimal forms are scored separately. This measures performance on the course validation split only.

Load the base model using Transformers, then load this adapter with PEFT. The course repository's code/lora.py implements the prompt and decoding procedure.
""", encoding="utf-8")
