"""Dataset loading, WikiText-103 cleaning, and synthetic GEC pair generation."""

from __future__ import annotations

import os
import random
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


def load_wikitext_dataset(offline_first: bool = True):
    """Load Salesforce/wikitext (wikitext-103-raw-v1), preferring local cache to avoid hub timeouts."""
    if offline_first:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

    from datasets import load_dataset

    try:
        return load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")
    except Exception:
        # Retry online if local cache is not present yet.
        os.environ["HF_HUB_OFFLINE"] = "0"
        os.environ["HF_DATASETS_OFFLINE"] = "0"
        return load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")


def detokenize_wikitext(text: str) -> str:
    """Normalize WikiText-103 raw punctuation and spacing into natural English prose."""
    if not text:
        return ""

    s = text.strip()
    if not s or (s.startswith("=") and s.endswith("=")):
        return ""

    # WikiText escaped punctuation tokens
    s = s.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    s = s.replace("@-@", "-").replace("@,@", ",").replace("@.@", ".")

    # Remove spaces before standard punctuation
    s = re.sub(r"\s+([,.;:!?%])", r"\1", s)
    # Fix contractions and possessives
    s = re.sub(r"\s+('s|'t|'re|'ve|'ll|'m|'d|n't)\b", r"\1", s)
    # Fix bracket spacing
    s = re.sub(r"\(\s+", "(", s)
    s = re.sub(r"\s+\)", ")", s)
    s = re.sub(r"\[\s+", "[", s)
    s = re.sub(r"\s+\]", "]", s)
    # Fix paired double quotes
    s = re.sub(r'"\s+([^"]+?)\s+"', r'"\1"', s)
    # Collapse multiple spaces
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'])")


def is_clean_sentence(sentence: str, min_chars: int = 30, max_chars: int = 160) -> bool:
    """Return True if a sentence is well-formed English suitable for GEC & LM training."""
    if not (min_chars <= len(sentence) <= max_chars):
        return False
    if sentence[-1] not in ".!?":
        return False
    if not sentence[0].isupper():
        return False
    # Filter sentences heavy in non-ASCII, math symbols, or unmatched quotes/parens
    ascii_ratio = sum(1 for c in sentence if ord(c) < 128) / len(sentence)
    if ascii_ratio < 0.96:
        return False
    if sentence.count("(") != sentence.count(")"):
        return False
    if any(tok in sentence for tok in ("==", "@@", "http", "www.")):
        return False
    words = sentence.split()
    if len(words) < 6 or len(words) > 32:
        return False
    return True


def extract_clean_sentences(
    split_dataset,
    max_sentences: int = 2000,
    scan_limit: Optional[int] = None,
    min_chars: int = 30,
    max_chars: int = 160,
) -> List[str]:
    """Extract clean, natural English sentences from a WikiText-103 dataset split."""
    sentences: List[str] = []
    seen = set()

    total_rows = len(split_dataset)
    limit = min(total_rows, scan_limit) if scan_limit is not None else total_rows

    for idx in range(limit):
        raw = split_dataset[idx]["text"]
        cleaned_para = detokenize_wikitext(raw)
        if not cleaned_para:
            continue

        for sent in _SENTENCE_SPLIT_RE.split(cleaned_para):
            sent = sent.strip()
            if is_clean_sentence(sent, min_chars=min_chars, max_chars=max_chars):
                if sent not in seen:
                    seen.add(sent)
                    sentences.append(sent)
                    if len(sentences) >= max_sentences:
                        return sentences
    return sentences


# --- Synthetic Grammar Error Injection Rules ---

_AUX_SWAPS: Dict[str, str] = {
    "is": "are",
    "are": "is",
    "was": "were",
    "were": "was",
    "has": "have",
    "have": "has",
    "does": "do",
    "do": "does",
    "isn't": "aren't",
    "aren't": "isn't",
    "wasn't": "weren't",
    "weren't": "wasn't",
    "doesn't": "don't",
    "don't": "doesn't",
}

_VERB_TENSE_CORRUPTIONS: Dict[str, List[str]] = {
    "went": ["go", "goed"],
    "bought": ["buy", "buyed"],
    "took": ["take", "taked"],
    "made": ["make", "maked"],
    "came": ["come", "comed"],
    "saw": ["see", "seed"],
    "wrote": ["write", "writed"],
    "written": ["write", "wrote"],
    "spoke": ["speak"],
    "began": ["begin", "begun"],
    "became": ["become"],
    "gave": ["give", "gived"],
    "given": ["give", "gave"],
    "found": ["find"],
    "told": ["tell", "telled"],
    "knew": ["know", "knowed"],
    "known": ["know"],
    "felt": ["feel"],
    "left": ["leave"],
    "kept": ["keep"],
    "held": ["hold"],
    "brought": ["bring", "bringed"],
    "thought": ["think"],
    "built": ["build", "builded"],
    "sent": ["send"],
    "spent": ["spend"],
    "lost": ["lose"],
    "won": ["win"],
    "met": ["meet"],
    "paid": ["pay", "payed"],
    "said": ["say"],
    "ran": ["run", "runned"],
    "sat": ["sit"],
    "stood": ["stand"],
    "led": ["lead"],
    "taken": ["take"],
    "shown": ["show"],
    "received": ["receive", "recieved"],
    "started": ["start"],
    "worked": ["work"],
    "played": ["play"],
    "created": ["create"],
    "developed": ["develop"],
    "called": ["call"],
    "used": ["use"],
    "included": ["include"],
    "formed": ["form"],
    "released": ["release"],
    "appeared": ["appear"],
    "remained": ["remain"],
    "reached": ["reach"],
    "returned": ["return"],
    "moved": ["move"],
    "continued": ["continue"],
    "served": ["serve"],
    "described": ["describe"],
    "produced": ["produce"],
    "published": ["publish"],
    "takes": ["take"],
    "contains": ["contain"],
    "allows": ["allow"],
    "remains": ["remain"],
    "begins": ["begin"],
    "plays": ["play"],
    "shows": ["show"],
    "includes": ["include"],
    "becomes": ["become"],
    "makes": ["make"],
    "gives": ["give"],
    "uses": ["use"],
}

_PREP_SWAPS: Dict[str, List[str]] = {
    "in": ["on", "at"],
    "on": ["in", "at"],
    "at": ["in", "on"],
    "for": ["since", "to"],
    "since": ["for"],
    "between": ["among"],
    "among": ["between"],
    "into": ["in"],
    "by": ["with"],
}

_CONFUSABLES: Dict[str, str] = {
    "their": "there",
    "there": "their",
    "they're": "their",
    "its": "it's",
    "it's": "its",
    "your": "you're",
    "you're": "your",
    "then": "than",
    "than": "then",
    "these": "this",
    "those": "that",
    "fewer": "less",
    "many": "much",
}

_TYPOS: Dict[str, str] = {
    "receive": "recieve",
    "received": "recieved",
    "separate": "seperate",
    "definitely": "definately",
    "government": "goverment",
    "environment": "enviroment",
    "because": "becuase",
    "different": "diffrent",
    "important": "importent",
    "until": "untill",
    "through": "throught",
    "which": "wich",
    "with": "wtih",
    "don't": "dont",
    "didn't": "didnt",
    "can't": "cant",
    "won't": "wont",
    "isn't": "isnt",
    "wasn't": "wasnt",
    "doesn't": "doesnt",
}


def _preserve_case(template: str, replacement: str) -> str:
    if template.istitle():
        return replacement.capitalize()
    if template.isupper():
        return replacement.upper()
    return replacement


def _apply_single_corruption(tokens: List[str], rng: random.Random) -> Tuple[List[str], Optional[str]]:
    """Apply one grammatical or spelling error to a tokenized word list."""
    candidates: List[Tuple[int, str, List[str]]] = []

    for i, tok in enumerate(tokens):
        m = re.match(r"^([A-Za-z']+)([^A-Za-z']*)$", tok)
        if not m:
            continue
        word, trailing = m.group(1), m.group(2)
        low = word.lower()

        if low in _AUX_SWAPS:
            rep = _preserve_case(word, _AUX_SWAPS[low]) + trailing
            candidates.append((i, "aux_sva", [rep]))
        if low in _VERB_TENSE_CORRUPTIONS:
            bad = rng.choice(_VERB_TENSE_CORRUPTIONS[low])
            rep = _preserve_case(word, bad) + trailing
            candidates.append((i, "verb_tense", [rep]))
        if low in _PREP_SWAPS:
            bad = rng.choice(_PREP_SWAPS[low])
            rep = _preserve_case(word, bad) + trailing
            candidates.append((i, "preposition", [rep]))
        if low in _CONFUSABLES:
            rep = _preserve_case(word, _CONFUSABLES[low]) + trailing
            candidates.append((i, "confusable", [rep]))
        if low in _TYPOS:
            rep = _preserve_case(word, _TYPOS[low]) + trailing
            candidates.append((i, "spelling", [rep]))
        if low == "a" and i > 0:
            candidates.append((i, "article_swap", [_preserve_case(word, "an") + trailing]))
            candidates.append((i, "article_drop", []))
        elif low == "an" and i > 0:
            candidates.append((i, "article_swap", [_preserve_case(word, "a") + trailing]))
            candidates.append((i, "article_drop", []))
        elif low == "the" and 0 < i < len(tokens) - 1:
            candidates.append((i, "article_drop", []))

    if candidates:
        idx, err_type, replacement = rng.choice(candidates)
        new_tokens = tokens[:idx] + replacement + tokens[idx + 1 :]
        return new_tokens, err_type

    # Fallback: duplicate a short function word or lowercase sentence start
    for i, tok in enumerate(tokens):
        if tok.lower() in {"the", "in", "of", "to", "and"}:
            return tokens[: i + 1] + [tok.lower()] + tokens[i + 1 :], "word_repeat"

    if tokens and tokens[0][0].isupper():
        new_tokens = [tokens[0][0].lower() + tokens[0][1:]] + tokens[1:]
        return new_tokens, "capitalization"

    return tokens, None


@dataclass
class GECExample:
    corrupted: str
    clean: str
    error_types: List[str]


def corrupt_sentence(
    sentence: str,
    rng: Optional[random.Random] = None,
    min_errors: int = 1,
    max_errors: int = 2,
    identity_prob: float = 0.0,
) -> GECExample:
    """Create a synthetic corrupted version of a clean English sentence."""
    rng = rng or random.Random()
    if identity_prob > 0.0 and rng.random() < identity_prob:
        return GECExample(corrupted=sentence, clean=sentence, error_types=["identity"])

    tokens = sentence.split()
    n_errors = rng.randint(min_errors, max_errors)
    applied: List[str] = []

    for _ in range(n_errors):
        updated, err_type = _apply_single_corruption(tokens, rng)
        if err_type is not None and updated != tokens:
            tokens = updated
            applied.append(err_type)

    corrupted = " ".join(tokens)
    if corrupted == sentence and len(tokens) >= 4:
        # Force a mild typo/lowercase edit if rule matching missed
        if tokens[0][0].isupper():
            tokens[0] = tokens[0][0].lower() + tokens[0][1:]
            corrupted = " ".join(tokens)
            applied.append("capitalization")

    return GECExample(corrupted=corrupted, clean=sentence, error_types=applied or ["identity"])


# Curated everyday grammar pairs mixed lightly into training/eval so the model
# handles conversational prompts in addition to encyclopedic WikiText prose.
CONVERSATIONAL_GEC_SEED: List[Tuple[str, str]] = [
    ("She go to school yesterday and buyed a book.", "She went to school yesterday and bought a book."),
    ("He dont like apples because it are sour.", "He doesn't like apples because they are sour."),
    ("I has been waiting for you since two hour.", "I have been waiting for you for two hours."),
    ("They was playing football in the park yesterday.", "They were playing football in the park yesterday."),
    ("My friend live in London with his family.", "My friend lives in London with his family."),
    ("We didn't saw nobody at the station.", "We didn't see anybody at the station."),
    ("She is an good student who study every day.", "She is a good student who studies every day."),
    ("The dogs barks loudly when someone knock on the door.", "The dogs bark loudly when someone knocks on the door."),
    ("I am agree with your opinion on this topic.", "I agree with your opinion on this topic."),
    ("He have wrote three emails this morning.", "He has written three emails this morning."),
    ("There is many reasons to learn natural language processing.", "There are many reasons to learn natural language processing."),
    ("Please recieve this message before you leave.", "Please receive this message before you leave."),
    ("Their going to present the project tomorrow.", "They're going to present the project tomorrow."),
    ("The model perform good on unseen validation data.", "The model performs well on unseen validation data."),
    ("Can you told me where the library is?", "Can you tell me where the library is?"),
    ("This books are very helpful for beginners.", "These books are very helpful for beginners."),
    ("He taked the train becuase his car was broken.", "He took the train because his car was broken."),
    ("i want to improve my english grammar skills.", "I want to improve my English grammar skills."),
    ("Each of the students have submitted their assignment.", "Each of the students has submitted their assignment."),
    ("She runs faster then anyone else on the team.", "She runs faster than anyone else on the team."),
]


def build_gec_pairs(
    sentences: Sequence[str],
    seed: int = 42,
    identity_prob: float = 0.12,
    include_conversational_aug: bool = True,
) -> List[GECExample]:
    """Generate a list of (corrupted, clean) GEC examples from clean sentences."""
    rng = random.Random(seed)
    examples: List[GECExample] = []

    for sent in sentences:
        examples.append(corrupt_sentence(sent, rng=rng, min_errors=1, max_errors=2, identity_prob=identity_prob))

    if include_conversational_aug:
        # Include clean identity copies of conversational examples + their corrupted forms
        for bad, clean in CONVERSATIONAL_GEC_SEED:
            examples.append(GECExample(corrupted=bad, clean=clean, error_types=["conversational"]))
            examples.append(GECExample(corrupted=clean, clean=clean, error_types=["identity"]))

    rng.shuffle(examples)
    return examples
