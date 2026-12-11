"""Interactive & one-shot CLI for Grammar Correction and Predictive Text."""

from __future__ import annotations

import argparse
import json
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

from src.pipeline import SmartWritingAssistant


def _format_edits(edits) -> str:
    changes = []
    for e in edits:
        if e.op == "replace":
            changes.append(f"[{e.original} -> {e.corrected}]")
        elif e.op == "delete":
            changes.append(f"[-{e.original}]")
        elif e.op == "insert":
            changes.append(f"[+{e.corrected}]")
    return " ".join(changes) if changes else "No grammatical changes needed."


def _print_response(resp) -> None:
    print("\n--- Grammar Correction (google/flan-t5-small) ---")
    print(f"Original : {resp.grammar.original}")
    print(f"Corrected: {resp.grammar.corrected}")
    print(f"Changes  : {_format_edits(resp.grammar.edits)}")
    print(f"Latency  : {resp.grammar.latency_ms:.1f} ms")

    print("\n--- Predictive Text (distilbert/distilgpt2) ---")
    print("Top Next-Word Suggestions:")
    for i, cand in enumerate(resp.predictive.next_words, 1):
        print(f"  {i}. {cand.word:<16} ({cand.probability * 100:5.1f}%)")
    print("Sentence Completions:")
    for i, comp in enumerate(resp.predictive.completions, 1):
        print(f"  {i}. {comp}")
    print(f"Latency  : {resp.predictive.latency_ms:.1f} ms\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Grammar Correction & Predictive Text CLI")
    parser.add_argument("--grammar", type=str, help="Run grammar correction only on text.")
    parser.add_argument("--predict", type=str, help="Run predictive text only on prompt.")
    parser.add_argument("--assist", type=str, help="Run combined grammar + predictive text.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of next-word candidates.")
    parser.add_argument("--completions", type=int, default=3, help="Number of phrase completions.")
    parser.add_argument("--json", action="store_true", help="Print output as JSON.")
    args = parser.parse_args()

    assistant = SmartWritingAssistant(local_files_only=True)
    print(
        f"Loaded Grammar Model: {assistant.grammar.model_source} | "
        f"Predictive Model: {assistant.predictive.model_source}",
        file=sys.stderr,
    )

    if args.grammar:
        res = assistant.grammar.correct(args.grammar)
        if args.json:
            print(json.dumps(res.to_dict(), indent=2))
        else:
            print(f"Original : {res.original}")
            print(f"Corrected: {res.corrected}")
            print(f"Changes  : {_format_edits(res.edits)}")
        return

    if args.predict:
        res = assistant.predictive.predict(
            args.predict, top_k=args.top_k, num_completions=args.completions
        )
        if args.json:
            print(json.dumps(res.to_dict(), indent=2))
        else:
            for i, c in enumerate(res.next_words, 1):
                print(f"Word {i}: {c.word} ({c.probability * 100:.1f}%)")
            for i, comp in enumerate(res.completions, 1):
                print(f"Completion {i}: {comp}")
        return

    if args.assist:
        resp = assistant.assist(
            args.assist, top_k=args.top_k, num_completions=args.completions
        )
        if args.json:
            print(json.dumps(resp.to_dict(), indent=2))
        else:
            _print_response(resp)
        return

    # Interactive REPL
    print("\nSmart Writing Assistant (type 'quit' or 'exit' to stop)")
    while True:
        try:
            text = input("Enter text > ")
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if text.strip().lower() in {"quit", "exit"}:
            break
        if not text.strip():
            continue
        resp = assistant.assist(text, top_k=args.top_k, num_completions=args.completions)
        _print_response(resp)


if __name__ == "__main__":
    main()
