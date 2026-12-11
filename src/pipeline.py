"""Unified Smart Writing Assistant combining Grammar Correction and Predictive Text."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

from .grammar_model import GrammarCorrector, GrammarResult
from .predictive_model import PredictiveResult, PredictiveTextEngine


@dataclass
class AssistantResponse:
    input_text: str
    grammar: GrammarResult
    predictive: PredictiveResult

    def to_dict(self) -> Dict:
        return {
            "input_text": self.input_text,
            "grammar": self.grammar.to_dict(),
            "predictive": self.predictive.to_dict(),
        }


class SmartWritingAssistant:
    """Two-stage NLP assistant:
    1. Corrects grammar & spelling with google/flan-t5-small.
    2. Generates next-word predictions & completions with distilbert/distilgpt2
       conditioned on the grammatically clean context.
    """

    def __init__(
        self,
        grammar_model_path: Optional[str] = None,
        predictive_model_path: Optional[str] = None,
        local_files_only: bool = True,
    ) -> None:
        self.grammar = GrammarCorrector(
            model_name_or_path=grammar_model_path,
            local_files_only=local_files_only,
        )
        self.predictive = PredictiveTextEngine(
            model_name_or_path=predictive_model_path,
            local_files_only=local_files_only,
        )

    def assist(
        self,
        text: str,
        top_k: int = 5,
        num_completions: int = 3,
        max_new_tokens: int = 18,
        use_corrected_for_prediction: bool = True,
    ) -> AssistantResponse:
        """Run grammar correction and predictive text on input text."""
        grammar_res = self.grammar.correct(text)
        pred_prompt = grammar_res.corrected if use_corrected_for_prediction else text
        # If user is mid-sentence (no ending punctuation), don't let auto-added '.' close the clause before predicting
        if (
            use_corrected_for_prediction
            and not text.rstrip().endswith((".", "!", "?"))
            and pred_prompt.endswith(".")
        ):
            pred_prompt = pred_prompt[:-1].rstrip()
        # Preserve trailing space if user is actively typing the next word
        if text.endswith(" ") and not pred_prompt.endswith(" "):
            pred_prompt = pred_prompt + " "

        predictive_res = self.predictive.predict(
            pred_prompt,
            top_k=top_k,
            num_completions=num_completions,
            max_new_tokens=max_new_tokens,
        )
        return AssistantResponse(
            input_text=text,
            grammar=grammar_res,
            predictive=predictive_res,
        )
