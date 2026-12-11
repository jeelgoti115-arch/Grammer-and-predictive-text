"""Train and evaluate Grammar Correction (Flan-T5) & Predictive Text (DistilGPT2) on WikiText-103."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

from src.dataset_utils import (
    CONVERSATIONAL_GEC_SEED,
    GECExample,
    build_gec_pairs,
    extract_clean_sentences,
    load_wikitext_dataset,
)
from src.evaluate import evaluate_grammar_model, evaluate_predictive_model
from src.grammar_model import (
    DEFAULT_BASE_MODEL as GEC_BASE_MODEL,
    DEFAULT_FINETUNED_DIR as GEC_OUT_DIR,
    GrammarCorrector,
)
from src.predictive_model import (
    DEFAULT_BASE_MODEL as LM_BASE_MODEL,
    DEFAULT_FINETUNED_DIR as LM_OUT_DIR,
    PredictiveTextEngine,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune and evaluate NLP models on WikiText-103.")
    parser.add_argument("--gec-train-size", type=int, default=800, help="Clean WikiText train sentences for GEC.")
    parser.add_argument("--gec-eval-size", type=int, default=100, help="Clean WikiText eval sentences for GEC.")
    parser.add_argument("--gec-epochs", type=int, default=2, help="GEC fine-tuning epochs.")
    parser.add_argument("--gec-batch-size", type=int, default=8, help="GEC batch size.")
    parser.add_argument("--gec-max-steps", type=int, default=160, help="Max optimizer steps for GEC.")
    parser.add_argument("--lm-train-size", type=int, default=600, help="Clean WikiText train sentences for DistilGPT2.")
    parser.add_argument("--lm-eval-size", type=int, default=100, help="Clean WikiText eval sentences for DistilGPT2.")
    parser.add_argument("--lm-batch-size", type=int, default=8, help="DistilGPT2 batch size.")
    parser.add_argument("--lm-max-steps", type=int, default=60, help="Max optimizer steps for DistilGPT2.")
    parser.add_argument("--skip-baseline", action="store_true", help="Skip baseline evaluation before fine-tuning.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("1. Loading Salesforce/wikitext (wikitext-103-raw-v1)...")
    ds = load_wikitext_dataset(offline_first=True)

    train_sentences = extract_clean_sentences(
        ds["train"],
        max_sentences=max(args.gec_train_size, args.lm_train_size),
        scan_limit=25000,
    )
    val_sentences = extract_clean_sentences(
        ds["validation"],
        max_sentences=args.gec_eval_size,
        scan_limit=len(ds["validation"]),
    )
    test_sentences = extract_clean_sentences(
        ds["test"],
        max_sentences=max(args.gec_eval_size, args.lm_eval_size),
        scan_limit=len(ds["test"]),
    )

    print(
        f"   Extracted clean sentences -> train: {len(train_sentences)}, "
        f"val: {len(val_sentences)}, test: {len(test_sentences)}"
    )

    # Build GEC datasets
    gec_train = build_gec_pairs(
        train_sentences[: args.gec_train_size],
        seed=42,
        identity_prob=0.12,
        include_conversational_aug=True,
    )
    gec_val = build_gec_pairs(
        val_sentences[: args.gec_eval_size],
        seed=101,
        identity_prob=0.12,
        include_conversational_aug=False,
    )
    gec_test = build_gec_pairs(
        test_sentences[: args.gec_eval_size],
        seed=202,
        identity_prob=0.10,
        include_conversational_aug=False,
    )
    conv_test = [GECExample(corrupted=b, clean=c, error_types=["conversational"]) for b, c in CONVERSATIONAL_GEC_SEED[:10]]

    # --- Grammar Model: Baseline vs Fine-Tuned ---
    print("\n2. Loading google/flan-t5-small for Grammar Correction...")
    gec_model = GrammarCorrector(model_name_or_path=GEC_BASE_MODEL, local_files_only=True)

    gec_baseline = None
    conv_baseline = None
    if not args.skip_baseline:
        print("   Evaluating baseline google/flan-t5-small on WikiText-103 GEC test split...")
        gec_baseline = evaluate_grammar_model(gec_model, gec_test)
        conv_baseline = evaluate_grammar_model(gec_model, conv_test)
        print(
            f"   [Baseline Flan-T5] WikiText ExactMatch={gec_baseline['exact_match']:.3f}, "
            f"F0.5={gec_baseline['f0_5_score']:.3f} | Conv ExactMatch={conv_baseline['exact_match']:.3f}"
        )

    print(f"   Fine-tuning google/flan-t5-small (max_steps={args.gec_max_steps}, batch_size={args.gec_batch_size})...")
    gec_train_summary = gec_model.fine_tune(
        train_examples=gec_train,
        val_examples=gec_val,
        output_dir=GEC_OUT_DIR,
        epochs=args.gec_epochs,
        batch_size=args.gec_batch_size,
        lr=3e-4,
        max_steps=args.gec_max_steps,
    )
    print(f"   Saved fine-tuned GEC model to {GEC_OUT_DIR} in {gec_train_summary['elapsed_sec']}s")

    print("   Evaluating fine-tuned Flan-T5 GEC model...")
    gec_finetuned = evaluate_grammar_model(gec_model, gec_test)
    conv_finetuned = evaluate_grammar_model(gec_model, conv_test)
    print(
        f"   [Fine-tuned Flan-T5] WikiText ExactMatch={gec_finetuned['exact_match']:.3f}, "
        f"F0.5={gec_finetuned['f0_5_score']:.3f} | Conv ExactMatch={conv_finetuned['exact_match']:.3f}"
    )

    # --- Predictive Text Model: Baseline vs Domain-Adapted ---
    print("\n3. Loading distilbert/distilgpt2 for Predictive Text...")
    lm_model = PredictiveTextEngine(model_name_or_path=LM_BASE_MODEL, local_files_only=True)

    lm_eval_texts = test_sentences[: args.lm_eval_size]
    lm_baseline = None
    if not args.skip_baseline:
        print("   Evaluating baseline distilbert/distilgpt2 on WikiText-103 test sentences...")
        lm_baseline = evaluate_predictive_model(lm_model, lm_eval_texts)
        print(
            f"   [Baseline DistilGPT2] Perplexity={lm_baseline['perplexity']}, "
            f"Top1={lm_baseline['top1_next_word_acc']:.3f}, Top5={lm_baseline['top5_next_word_acc']:.3f}"
        )

    print(f"   Domain-adapting distilgpt2 on WikiText-103 (max_steps={args.lm_max_steps})...")
    lm_train_summary = lm_model.fine_tune(
        train_texts=train_sentences[: args.lm_train_size],
        val_texts=val_sentences,
        output_dir=LM_OUT_DIR,
        epochs=1,
        batch_size=args.lm_batch_size,
        lr=5e-5,
        max_steps=args.lm_max_steps,
    )
    print(f"   Saved fine-tuned DistilGPT2 to {LM_OUT_DIR} in {lm_train_summary['elapsed_sec']}s")

    print("   Evaluating domain-adapted DistilGPT2...")
    lm_finetuned = evaluate_predictive_model(lm_model, lm_eval_texts)
    print(
        f"   [Fine-tuned DistilGPT2] Perplexity={lm_finetuned['perplexity']}, "
        f"Top1={lm_finetuned['top1_next_word_acc']:.3f}, Top5={lm_finetuned['top5_next_word_acc']:.3f}"
    )

    report = {
        "dataset": {
            "name": "Salesforce/wikitext",
            "config": "wikitext-103-raw-v1",
            "raw_splits": {
                "train": len(ds["train"]),
                "validation": len(ds["validation"]),
                "test": len(ds["test"]),
            },
            "extracted_clean_sentences": {
                "train": len(train_sentences),
                "validation": len(val_sentences),
                "test": len(test_sentences),
            },
        },
        "grammar_correction": {
            "training": gec_train_summary,
            "wikitext_baseline": gec_baseline,
            "wikitext_finetuned": gec_finetuned,
            "conversational_baseline": conv_baseline,
            "conversational_finetuned": conv_finetuned,
        },
        "predictive_text": {
            "training": lm_train_summary,
            "wikitext_baseline": lm_baseline,
            "wikitext_finetuned": lm_finetuned,
        },
    }

    report_path = out_dir / "evaluation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nDone! Evaluation report written to {report_path}")


if __name__ == "__main__":
    main()
