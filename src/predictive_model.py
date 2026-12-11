"""Predictive Text & Sentence Completion module powered by distilbert/distilgpt2."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup


DEFAULT_BASE_MODEL = "distilbert/distilgpt2"
DEFAULT_FINETUNED_DIR = "models/distilgpt2-wikitext"


@dataclass
class WordCandidate:
    word: str
    probability: float
    completion: str

    def to_dict(self) -> Dict:
        return {
            "word": self.word,
            "probability": round(self.probability, 4),
            "completion": self.completion,
        }


@dataclass
class PredictiveResult:
    prompt: str
    next_words: List[WordCandidate]
    completions: List[str]
    latency_ms: float

    def to_dict(self) -> Dict:
        return {
            "prompt": self.prompt,
            "next_words": [w.to_dict() for w in self.next_words],
            "completions": self.completions,
            "latency_ms": round(self.latency_ms, 2),
        }


class PredictiveTextEngine:
    """Causal LM predictive text wrapper around distilbert/distilgpt2."""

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
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name_or_path, local_files_only=local_files_only
            ).to(self.device)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
            self.model = AutoModelForCausalLM.from_pretrained(model_name_or_path).to(self.device)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model.config.pad_token_id = self.tokenizer.pad_token_id
        self.model.eval()

    def predict_next_words(self, prompt: str, top_k: int = 5) -> List[WordCandidate]:
        """Return top-K next-word candidates with probabilities.

        If `prompt` ends with a trailing space, predicts the next whole word.
        If `prompt` ends mid-word (no trailing space), also completes the active partial word
        when matching tokens exist, falling back to next-token suggestions.
        """
        text = prompt if prompt else "The"
        ends_with_space = prompt.endswith(" ") or len(prompt) == 0

        if not ends_with_space and " " in prompt:
            context, partial = prompt.rsplit(" ", 1)
            context_with_space = context + " "
        elif not ends_with_space and " " not in prompt:
            context_with_space = ""
            partial = prompt
        else:
            context_with_space = text.rstrip()
            partial = ""

        # First handle partial word prefix completion cleanly if partial is alphabetic
        if partial and partial.isalpha() and context_with_space:
            enc = self.tokenizer(context_with_space.rstrip(), return_tensors="pt").to(self.device)
            with torch.no_grad():
                logits = self.model(**enc).logits[:, -1, :]
                probs = F.softmax(logits, dim=-1)[0]
            top_probs, top_ids = torch.topk(probs, k=min(400, probs.shape[0]))
            candidates: List[WordCandidate] = []
            seen = set()
            low_partial = partial.lower()
            for p, tid in zip(top_probs.tolist(), top_ids.tolist()):
                tok_str = self.tokenizer.decode([tid])
                stripped = tok_str.strip()
                if (
                    stripped
                    and stripped.lower().startswith(low_partial)
                    and len(stripped) > len(partial)
                    and stripped.isalpha()
                ):
                    key = stripped.lower()
                    if key not in seen:
                        seen.add(key)
                        candidates.append(
                            WordCandidate(
                                word=stripped,
                                probability=p,
                                completion=(context_with_space + stripped).strip(),
                            )
                        )
                        if len(candidates) >= top_k:
                            break
            if candidates:
                total_p = sum(c.probability for c in candidates) or 1.0
                for c in candidates:
                    c.probability = c.probability / total_p
                return candidates

        # Standard next-token prediction conditioned on full prompt
        query = text.rstrip() if ends_with_space else text
        enc = self.tokenizer(query, return_tensors="pt", truncation=True, max_length=256).to(self.device)
        with torch.no_grad():
            logits = self.model(**enc).logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)[0]

        top_probs, top_ids = torch.topk(probs, k=min(80, probs.shape[0]))
        candidates = []
        seen_words = set()
        eos_id = self.tokenizer.eos_token_id

        for p, tid in zip(top_probs.tolist(), top_ids.tolist()):
            if tid == eos_id:
                continue
            raw_tok = self.tokenizer.decode([tid])
            word = raw_tok.strip()
            if not word or not any(ch.isalnum() for ch in word):
                continue
            key = word.lower()
            if key in seen_words:
                continue
            seen_words.add(key)
            spacer = " " if (raw_tok.startswith(" ") or ends_with_space) else ""
            candidates.append(
                WordCandidate(
                    word=word,
                    probability=p,
                    completion=(query + spacer + word).strip(),
                )
            )
            if len(candidates) >= top_k:
                break

        return candidates

    def complete_sentence(
        self,
        prompt: str,
        max_new_tokens: int = 18,
        num_return_sequences: int = 3,
        temperature: float = 0.75,
        top_p: float = 0.92,
    ) -> List[str]:
        """Generate multi-word phrase/sentence continuations for the prompt."""
        base = prompt.strip() or "Natural language processing"
        enc = self.tokenizer(base, return_tensors="pt", truncation=True, max_length=256).to(self.device)
        prompt_len = enc["input_ids"].shape[1]

        with torch.no_grad():
            outputs = self.model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                top_k=50,
                repetition_penalty=1.15,
                num_return_sequences=num_return_sequences,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        completions: List[str] = []
        seen = set()
        for seq in outputs:
            gen_tokens = seq[prompt_len:]
            continuation = self.tokenizer.decode(gen_tokens, skip_special_tokens=True)
            sep = (
                ""
                if (not continuation or continuation[0].isspace() or continuation[0] in ",.!?;:'\"")
                else " "
            )
            full_text = (base + sep + continuation).strip()
            # Trim cleanly at first newline if any
            full_text = full_text.split("\n")[0].strip()
            if full_text and full_text not in seen:
                seen.add(full_text)
                completions.append(full_text)
        return completions

    def predict(
        self,
        prompt: str,
        top_k: int = 5,
        num_completions: int = 3,
        max_new_tokens: int = 18,
    ) -> PredictiveResult:
        """Run both top-k next-word suggestions and phrase completions."""
        t0 = time.perf_counter()
        next_words = self.predict_next_words(prompt, top_k=top_k)
        completions = self.complete_sentence(
            prompt,
            max_new_tokens=max_new_tokens,
            num_return_sequences=num_completions,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return PredictiveResult(
            prompt=prompt,
            next_words=next_words,
            completions=completions,
            latency_ms=latency_ms,
        )

    def compute_perplexity(self, texts: Sequence[str], max_length: int = 128) -> float:
        """Compute token-level perplexity across a corpus of texts."""
        self.model.eval()
        total_nll = 0.0
        total_tokens = 0

        for text in texts:
            if not text.strip():
                continue
            enc = self.tokenizer(
                text, return_tensors="pt", truncation=True, max_length=max_length
            ).to(self.device)
            input_ids = enc["input_ids"]
            if input_ids.shape[1] < 2:
                continue
            with torch.no_grad():
                out = self.model(**enc, labels=input_ids)
                # Causal LM cross-entropy loss averages over (seq_len - 1) tokens
                n_pred_tokens = input_ids.shape[1] - 1
                total_nll += float(out.loss.item()) * n_pred_tokens
                total_tokens += n_pred_tokens

        if total_tokens == 0:
            return float("inf")
        return math.exp(total_nll / total_tokens)

    def fine_tune(
        self,
        train_texts: Sequence[str],
        val_texts: Optional[Sequence[str]] = None,
        output_dir: str = DEFAULT_FINETUNED_DIR,
        epochs: int = 1,
        batch_size: int = 8,
        lr: float = 5e-5,
        max_length: int = 96,
        max_steps: Optional[int] = 80,
    ) -> Dict:
        """Domain-adapt distilgpt2 on clean WikiText-103 sentences."""
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        steps_per_epoch = max(1, (len(train_texts) + batch_size - 1) // batch_size)
        total_steps = max_steps if max_steps is not None else epochs * steps_per_epoch

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=max(1, int(0.1 * total_steps)),
            num_training_steps=total_steps,
        )

        pad_id = self.tokenizer.pad_token_id
        history: List[Dict] = []
        global_step = 0
        t_start = time.time()

        self.model.train()
        for epoch in range(1, epochs + 1):
            epoch_losses: List[float] = []
            for start in range(0, len(train_texts), batch_size):
                if max_steps is not None and global_step >= max_steps:
                    break
                batch = list(train_texts[start : start + batch_size])
                enc = self.tokenizer(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                ).to(self.device)
                labels = enc["input_ids"].clone()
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
            val_ppl = self.compute_perplexity(val_texts[:100]) if val_texts else None
            self.model.train()
            history.append(
                {
                    "epoch": epoch,
                    "step": global_step,
                    "train_loss": round(train_loss, 4),
                    "val_perplexity": round(val_ppl, 2) if val_ppl is not None else None,
                }
            )
            if max_steps is not None and global_step >= max_steps:
                break

        self.model.eval()
        self.model.save_pretrained(out_path)
        self.tokenizer.save_pretrained(out_path)
        self.model_source = str(out_path)

        summary = {
            "base_model": DEFAULT_BASE_MODEL,
            "output_dir": str(out_path),
            "train_samples": len(train_texts),
            "val_samples": len(val_texts) if val_texts else 0,
            "steps": global_step,
            "elapsed_sec": round(time.time() - t_start, 2),
            "history": history,
        }
        (out_path / "training_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        return summary
