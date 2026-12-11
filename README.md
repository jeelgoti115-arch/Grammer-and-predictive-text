# Grammar Correction & Predictive Text Assistant

An end-to-end NLP project combining two Hugging Face Transformer architectures trained and evaluated on **Salesforce/wikitext (`wikitext-103-raw-v1`)**:

- **Grammar Error Correction (GEC)**: [`google/flan-t5-small`](https://huggingface.co/google/flan-t5-small) fine-tuned on synthetic corrupted-to-clean WikiText-103 pairs (plus conversational augmentation) and saved to `models/flan-t5-gec`.
- **Predictive Text & Sentence Completion**: [`distilbert/distilgpt2`](https://huggingface.co/distilbert/distilgpt2) domain-adapted on clean WikiText-103 sentences and saved to `models/distilgpt2-wikitext`.

---

## Project Structure

```text
Grammer_and_predictive_text/
├── 1.ipynb                      # Complete end-to-end Jupyter notebook with executed outputs
├── train.py                     # Fine-tuning & evaluation pipeline on WikiText-103
├── cli.py                       # Interactive REPL & one-shot terminal CLI
├── app.py                       # Local Web UI + REST API server (stdlib ThreadingHTTPServer)
├── static/
│   └── index.html               # Dark-mode Writing Studio frontend (live chips, diff view, metrics)
├── src/
│   ├── __init__.py
│   ├── dataset_utils.py         # WikiText-103 loader, detokenizer, & synthetic GEC error generator
│   ├── grammar_model.py         # GrammarCorrector (Flan-T5 wrapper + word-level diff spans)
│   ├── predictive_model.py      # PredictiveTextEngine (DistilGPT2 next-word + completion + perplexity)
│   ├── pipeline.py              # Unified SmartWritingAssistant (Grammar -> Predictive Text)
│   └── evaluate.py              # Exact Match, F0.5, Perplexity, Top-1 / Top-5 evaluation metrics
├── models/
│   ├── flan-t5-gec/             # Fine-tuned Flan-T5 grammar corrector checkpoint
│   └── distilgpt2-wikitext/     # Domain-adapted DistilGPT2 predictive text checkpoint
├── outputs/
│   └── evaluation_report.json   # Quantitative before/after evaluation results
└── tests/
    └── test_project.py          # Unit & integration tests (dataset, models, unified pipeline, HTTP API)
```

---

## Evaluation Results (`outputs/evaluation_report.json`)

### 1. Grammar Correction (`google/flan-t5-small`)
Fine-tuned for 160 steps (batch size 8, 840 training pairs, 80 validation pairs):

| Test Set | Model | Exact Match | Edit Precision | Edit Recall | F0.5 Score | Avg Char Similarity |
|---|---|---:|---:|---:|---:|---:|
| WikiText-103 Test (80) | Baseline `google/flan-t5-small` | 13.75% | 0.1724 | 0.0515 | 0.1174 | 0.9692 |
| WikiText-103 Test (80) | Fine-tuned `models/flan-t5-gec` | **48.75%** | **0.7778** | **0.5773** | **0.7273** | **0.9883** |
| Conversational GEC (10) | Baseline `google/flan-t5-small` | 20.00% | 0.4286 | 0.1875 | 0.3409 | 0.9158 |
| Conversational GEC (10) | Fine-tuned `models/flan-t5-gec` | **80.00%** | **0.8750** | **0.8750** | **0.8750** | **0.9855** |

### 2. Predictive Text (`distilbert/distilgpt2`)
Domain-adapted for 60 steps on 500 clean WikiText-103 sentences (evaluated on 80 held-out test sentences):

| Model | WikiText-103 Test Perplexity | Top-1 Next-Word Acc | Top-5 Next-Word Acc |
|---|---:|---:|---:|
| Baseline `distilbert/distilgpt2` | 110.94 | 30.00% | 46.25% |
| Fine-tuned `models/distilgpt2-wikitext` | **92.04** | 25.00% | 45.00% |

---

## Quick Start

Use the project virtual environment (`nlp/`):

### 1. Run the Interactive Web Studio
```powershell
.\nlp\Scripts\python.exe app.py --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` in your browser to:
- Type with live next-word suggestion chips (press **Tab** or click a chip to insert)
- Click **Check Grammar & Predict** to inspect word-level red/green grammar diffs and apply fixes in one click
- View full sentence completions and live evaluation metrics

### 2. Run the Terminal CLI
Interactive mode:
```powershell
.\nlp\Scripts\python.exe cli.py
```
One-shot mode:
```powershell
.\nlp\Scripts\python.exe cli.py --assist "She go to school yesterday and buyed a book."
```

### 3. Re-run Training & Evaluation
```powershell
.\nlp\Scripts\python.exe train.py
```

### 4. Run Automated Tests
```powershell
.\nlp\Scripts\python.exe -m unittest discover -s tests -v
```
