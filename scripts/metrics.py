"""Metrics for grounded answering. No model code here, so everything is quick to test."""
import re
from collections import Counter

from common import TOP_K

# --- Text helpers -----------------------------------------------------------------------------

CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
ABSTAIN = re.compile(
    r"\b(?:do(?:es)? not|don't|doesn't|did not|cannot|can't|no|not|none)\b[^.]{0,80}"
    r"\b(?:contain|provide|mention|include|specif|answer|state|discuss|address|information|found|available)",
    re.I,
)


def parse_citations(text):
    """'... [1], [2, 3]' -> {1, 2, 3}"""
    return {int(n) for group in CITATION.findall(text) for n in group.split(",")}


def is_abstention(text):
    """Heuristic: does the first sentence say the answer is missing? Spot-check it on real outputs."""
    first = re.split(r"(?<=[.!?])\s", text.strip(), maxsplit=1)[0]
    return bool(ABSTAIN.search(first))


def normalise(text):
    """Lower-case, drop citations, punctuation and articles, then split into tokens."""
    text = CITATION.sub(" ", text.lower())
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\b(?:a|an|the)\b", " ", text).split()


def format_valid(text, abstained):
    """Answers must cite at least one real passage. Refusals must cite none."""
    cited = parse_citations(text)
    return not cited if abstained else bool(cited) and all(1 <= c <= TOP_K for c in cited)


# --- Per-example metrics ----------------------------------------------------------------------

def token_f1(prediction, reference):
    """Token-overlap F1 between two strings, from 0.0 to 1.0."""
    pred, ref = normalise(prediction), normalise(reference)
    shared = sum((Counter(pred) & Counter(ref)).values())
    if shared == 0:
        return 0.0
    prec, rec = shared / len(pred), shared / len(ref)
    f1 = 2 * prec * rec / (prec + rec)
    return f1

def citation_scores(cited, gold):
    """Return (precision, recall) for one answerable example. Both arguments are sets of ids.

    precision: share of cited passages that are gold. None if nothing was cited.
    recall:    share of gold passages that were cited.
    """

    hits = len(cited & gold)
    prec = hits / len(cited) if cited else None
    return prec, hits / len(gold)


# --- Metrics over the whole set ---------------------------------------------------------------

def abstention_rates(rows):
    """rows: dicts with boolean "answerable" and "abstained".

    Returns {"abstention_accuracy": ..., "false_abstention_rate": ...}.
    Use None for a rate that has no examples to be measured on.
    """
    return {
        "abstention_accuracy": mean(r["abstained"] for r in rows if not r["answerable"]),
        "false_abstention_rate": mean(r["abstained"] for r in rows if r["answerable"]),
    }


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def score_example(example, output, reference=None):
    """Score one model output against one dataset example."""
    reference = reference or example["messages"][-1]["content"]
    abstained = is_abstention(output)
    row = {
        "id": example["id"],
        "answerable": example["answerable"],
        "abstained": abstained,
        "format_valid": format_valid(output, abstained),
        "gold_passage_ids": example["gold_passage_ids"],
        "reference": reference,
        "output": output,
    }
    if example["answerable"]:
        row["f1"] = token_f1(output, reference)
        row["exact_match"] = normalise(output) == normalise(reference)
        row["citation_precision"], row["citation_recall"] = citation_scores(
            parse_citations(output), set(example["gold_passage_ids"])
        )
    return row


def summarise(rows):
    """Average the rows. Correctness and citation metrics cover answerable examples only."""
    answer_metrics = ["f1", "exact_match", "citation_precision", "citation_recall"]
    return {
        "n": len(rows),
        "n_answerable": sum(r["answerable"] for r in rows),
        **{m: mean(r.get(m) for r in rows) for m in answer_metrics},
        **abstention_rates(rows),
        "format_validity": mean(r["format_valid"] for r in rows),
    }
