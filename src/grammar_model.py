"""Grammar Error Correction (GEC) module powered by google/flan-t5-small."""

from __future__ import annotations

import difflib
import json
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup

from .dataset_utils import GECExample


DEFAULT_BASE_MODEL = "google/flan-t5-small"
DEFAULT_FINETUNED_DIR = "models/flan-t5-gec"
PROMPT_PREFIX = "fix grammar: "


@dataclass
class EditSpan:
    op: str  # "equal", "replace", "delete", "insert"
    original: str
    corrected: str


@dataclass
class GrammarResult:
    original: str
    corrected: str
    changed: bool
    edits: List[EditSpan]
    latency_ms: float

    def to_dict(self) -> Dict:
        return {
            "original": self.original,
            "corrected": self.corrected,
            "changed": self.changed,
            "edits": [asdict(e) for e in self.edits],
            "latency_ms": round(self.latency_ms, 2),
        }


_DIFF_TOKEN_RE = re.compile(r"[A-Za-z0-9']+|[.,!?;:\"'()\-]+|[^\sA-Za-z0-9']")


def compute_word_edits(original: str, corrected: str) -> List[EditSpan]:
    """Compute token-level edit spans (separating punctuation from words)."""
    orig_words = _DIFF_TOKEN_RE.findall(original)
    corr_words = _DIFF_TOKEN_RE.findall(corrected)
    matcher = difflib.SequenceMatcher(None, orig_words, corr_words)
    spans: List[EditSpan] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        spans.append(
            EditSpan(
                op=tag,
                original=" ".join(orig_words[i1:i2]),
                corrected=" ".join(corr_words[j1:j2]),
            )
        )
    return spans


_MULTI_SENT_RE = re.compile(r"(?<=[.!?])\s+")


class GrammarCorrector:
    """Seq2Seq grammar correction wrapper around google/flan-t5-small."""

    def __init__(
        self,
        model_name_or_path: Optional[str] = None,
        local_files_only: bool = True,
        device: Optional[str] = None,
    ) -> None:
        if model_name_or_path is None:
            model_name_or_path = (
                DEFAULT_FINETUNED_DIR if Path(DEFAULT_FINETUNED_DIR).exists() else DEFAULT_BASE_MODEL
            )

        self.model_source = model_name_or_path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name_or_path, local_files_only=local_files_only
            )
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                model_name_or_path, local_files_only=local_files_only
            ).to(self.device)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name_or_path).to(self.device)

        self.model.eval()

    def _correct_single(self, sentence: str, num_beams: int = 4, max_new_tokens: int = 128) -> str:
        prompt = PROMPT_PREFIX + sentence.strip()
        enc = self.tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=256
        ).to(self.device)
        with torch.no_grad():
            out = self.model.generate(
                **enc,
                num_beams=num_beams,
                max_new_tokens=max_new_tokens,
                early_stopping=True,
            )
        decoded = self.tokenizer.decode(out[0], skip_special_tokens=True).strip()
        # Strip accidental prompt echo if base un-tuned model repeats prefix
        if decoded.lower().startswith(PROMPT_PREFIX):
            decoded = decoded[len(PROMPT_PREFIX) :].strip()
        return decoded or sentence.strip()

    def correct(self, text: str, num_beams: int = 4, max_new_tokens: int = 128) -> GrammarResult:
        """Correct grammar in a sentence or multi-sentence paragraph."""
        t0 = time.perf_counter()
        cleaned = text.strip()
        if not cleaned:
            return GrammarResult(
                original=text,
                corrected=text,
                changed=False,
                edits=[],
                latency_ms=0.0,
            )

        parts = _MULTI_SENT_RE.split(cleaned)
        if len(parts) <= 1:
            corrected = self._correct_single(cleaned, num_beams=num_beams, max_new_tokens=max_new_tokens)
        else:
            corrected_parts = [
                self._correct_single(part, num_beams=num_beams, max_new_tokens=max_new_tokens)
                for part in parts
                if part.strip()
            ]
            corrected = " ".join(corrected_parts)

        # Do not force-append a trailing period to unfinished phrases/fragments
        if not cleaned.endswith((".", "!", "?")) and corrected.endswith("."):
            corrected = corrected[:-1].rstrip()

        latency_ms = (time.perf_counter() - t0) * 1000.0
        edits = compute_word_edits(cleaned, corrected)
        return GrammarResult(
            original=cleaned,
            corrected=corrected,
            changed=(cleaned != corrected),
            edits=edits,
            latency_ms=latency_ms,
        )

    def correct_batch(
        self,
        texts: Sequence[str],
        batch_size: int = 16,
        num_beams: int = 4,
        max_new_tokens: int = 96,
    ) -> List[str]:
        """Batch-correct a sequence of sentences for fast evaluation."""
        results: List[str] = []
        for start in range(0, len(texts), batch_size):
            batch = [PROMPT_PREFIX + t.strip() for t in texts[start : start + batch_size]]
            enc = self.tokenizer(
                batch, return_tensors="pt", padding=True, truncation=True, max_length=128
            ).to(self.device)
            with torch.no_grad():
                out = self.model.generate(
                    **enc,
                    num_beams=num_beams,
                    max_new_tokens=max_new_tokens,
                    early_stopping=True,
                )
            for raw_txt, seq in zip(texts[start : start + batch_size], out):
                decoded = self.tokenizer.decode(seq, skip_special_tokens=True).strip()
                if decoded.lower().startswith(PROMPT_PREFIX):
                    decoded = decoded[len(PROMPT_PREFIX) :].strip()
                results.append(decoded or raw_txt.strip())
        return results

    def _eval_loss(self, examples: Sequence[GECExample], batch_size: int = 16, max_length: int = 96) -> float:
        self.model.eval()
        losses: List[float] = []
        pad_id = self.tokenizer.pad_token_id
        for start in range(0, len(examples), batch_size):
            batch = examples[start : start + batch_size]
            src = [PROMPT_PREFIX + ex.corrupted for ex in batch]
            tgt = [ex.clean for ex in batch]
            enc = self.tokenizer(
                src, return_tensors="pt", padding=True, truncation=True, max_length=max_length
            ).to(self.device)
            labels = self.tokenizer(
                tgt, return_tensors="pt", padding=True, truncation=True, max_length=max_length
            ).input_ids.to(self.device)
            labels[labels == pad_id] = -100
            with torch.no_grad():
                loss = self.model(**enc, labels=labels).loss
            losses.append(float(loss.item()))
        return sum(losses) / max(len(losses), 1)

    def fine_tune(
        self,
        train_examples: Sequence[GECExample],
        val_examples: Optional[Sequence[GECExample]] = None,
        output_dir: str = DEFAULT_FINETUNED_DIR,
        epochs: int = 3,
        batch_size: int = 8,
        lr: float = 3e-4,
        max_length: int = 96,
        max_steps: Optional[int] = None,
    ) -> Dict:
        """Fine-tune flan-t5-small on (corrupted -> clean) GEC pairs."""
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        pad_id = self.tokenizer.pad_token_id
        steps_per_epoch = max(1, (len(train_examples) + batch_size - 1) // batch_size)
        total_steps = max_steps if max_steps is not None else epochs * steps_per_epoch

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=max(1, int(0.08 * total_steps)),
            num_training_steps=total_steps,
        )

        history: List[Dict] = []
        global_step = 0
        t_start = time.time()

        self.model.train()
        for epoch in range(1, epochs + 1):
            epoch_losses: List[float] = []
            for start in range(0, len(train_examples), batch_size):
                if max_steps is not None and global_step >= max_steps:
                    break
                batch = train_examples[start : start + batch_size]
                src = [PROMPT_PREFIX + ex.corrupted for ex in batch]
                tgt = [ex.clean for ex in batch]

                enc = self.tokenizer(
                    src, return_tensors="pt", padding=True, truncation=True, max_length=max_length
                ).to(self.device)
                labels = self.tokenizer(
                    tgt, return_tensors="pt", padding=True, truncation=True, max_length=max_length
                ).input_ids.to(self.device)
                labels[labels == pad_id] = -100

                optimizer.zero_grad()
                loss = self.model(**enc, labels=labels).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

                global_step += 1
                epoch_losses.append(float(loss.item()))

            train_loss = sum(epoch_losses) / max(len(epoch_losses), 1)
            val_loss = (
                self._eval_loss(val_examples, batch_size=batch_size * 2, max_length=max_length)
                if val_examples
                else None
            )
            self.model.train()
            entry = {
                "epoch": epoch,
                "step": global_step,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4) if val_loss is not None else None,
            }
            history.append(entry)
            if max_steps is not None and global_step >= max_steps:
                break

        self.model.eval()
        self.model.save_pretrained(out_path)
        self.tokenizer.save_pretrained(out_path)
        self.model_source = str(out_path)

        summary = {
            "base_model": DEFAULT_BASE_MODEL,
            "output_dir": str(out_path),
            "train_samples": len(train_examples),
            "val_samples": len(val_examples) if val_examples else 0,
            "steps": global_step,
            "elapsed_sec": round(time.time() - t_start, 2),
            "history": history,
        }
        (out_path / "training_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        return summary
