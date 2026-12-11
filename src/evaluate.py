"""Evaluation metrics for Grammar Error Correction (Flan-T5) and Predictive Text (DistilGPT2)."""

from __future__ import annotations

import difflib
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F

from .dataset_utils import GECExample
from .grammar_model import GrammarCorrector
from .predictive_model import PredictiveTextEngine


def _word_edit_set(src: str, tgt: str) -> set:
    """Return a set of (tag, src_span, tgt_span) edits from src -> tgt."""
    s_words = src.split()
    t_words = tgt.split()
    matcher = difflib.SequenceMatcher(None, s_words, t_words)
    edits = set()
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            edits.add((tag, i1, i2, " ".join(s_words[i1:i2]), " ".join(t_words[j1:j2])))
    return edits


def evaluate_grammar_model(
    corrector: GrammarCorrector,
    examples: Sequence[GECExample],
    batch_size: int = 16,
) -> Dict:
    """Evaluate GrammarCorrector on (corrupted, clean) GEC pairs."""
    corrupted_texts = [ex.corrupted for ex in examples]
    gold_texts = [ex.clean for ex in examples]
    preds = corrector.correct_batch(corrupted_texts, batch_size=batch_size)

    exact_matches = 0
    case_insensitive_matches = 0
    char_ratios: List[float] = []
    baseline_char_ratios: List[float] = []

    tp = 0
    fp = 0
    fn = 0

    sample_rows: List[Dict] = []

    for idx, (src, pred, gold) in enumerate(zip(corrupted_texts, preds, gold_texts)):
        if pred == gold:
            exact_matches += 1
        if pred.lower() == gold.lower():
            case_insensitive_matches += 1

        char_ratios.append(difflib.SequenceMatcher(None, pred, gold).ratio())
        baseline_char_ratios.append(difflib.SequenceMatcher(None, src, gold).ratio())

        gold_edits = {(e[0], e[3], e[4]) for e in _word_edit_set(src, gold)}
        pred_edits = {(e[0], e[3], e[4]) for e in _word_edit_set(src, pred)}

        tp += len(gold_edits & pred_edits)
        fp += len(pred_edits - gold_edits)
        fn += len(gold_edits - pred_edits)

        if idx < 8:
            sample_rows.append({"input": src, "predicted": pred, "reference": gold})

    n = max(len(examples), 1)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    denom_f05 = 0.25 * precision + recall
    f05 = (1.25 * precision * recall / denom_f05) if denom_f05 > 0 else 0.0

    return {
        "model_source": corrector.model_source,
        "num_examples": len(examples),
        "exact_match": round(exact_matches / n, 4),
        "case_insensitive_match": round(case_insensitive_matches / n, 4),
        "edit_precision": round(precision, 4),
        "edit_recall": round(recall, 4),
        "f0_5_score": round(f05, 4),
        "avg_char_similarity": round(sum(char_ratios) / n, 4),
        "input_char_similarity": round(sum(baseline_char_ratios) / n, 4),
        "samples": sample_rows,
    }


def evaluate_predictive_model(
    engine: PredictiveTextEngine,
    sentences: Sequence[str],
    prefix_word_ratio: float = 0.6,
) -> Dict:
    """Evaluate PredictiveTextEngine perplexity and next-word Top-1 / Top-5 accuracy."""
    perplexity = engine.compute_perplexity(sentences)

    top1_hits = 0
    top5_hits = 0
    evaluated_prefixes = 0
    sample_rows: List[Dict] = []

    for sent in sentences:
        words = sent.split()
        if len(words) < 6:
            continue
        cut = max(3, int(len(words) * prefix_word_ratio))
        if cut >= len(words):
            cut = len(words) - 1

        prompt = " ".join(words[:cut])
        target_word = words[cut].strip(".,!?;:\"'()").lower()
        if not target_word:
            continue

        preds = engine.predict_next_words(prompt + " ", top_k=5)
        pred_words = [p.word.strip(".,!?;:\"'()").lower() for p in preds]

        if pred_words and pred_words[0] == target_word:
            top1_hits += 1
        if target_word in pred_words:
            top5_hits += 1
        evaluated_prefixes += 1

        if len(sample_rows) < 6:
            sample_rows.append(
                {
                    "prompt": prompt,
                    "actual_next": words[cut],
                    "top5_predicted": [p.word for p in preds],
                }
            )

    denom = max(evaluated_prefixes, 1)
    return {
        "model_source": engine.model_source,
        "num_sentences": len(sentences),
        "evaluated_prefixes": evaluated_prefixes,
        "perplexity": round(perplexity, 2),
        "top1_next_word_acc": round(top1_hits / denom, 4),
        "top5_next_word_acc": round(top5_hits / denom, 4),
        "samples": sample_rows,
    }
