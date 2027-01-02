"""Metrics for grounded answering. No model code here, so everything is quick to test."""
import re
from collections import Counter
from statistics import median

from common import DATA_DIR, TOP_K, read_jsonl

# --- Text helpers -----------------------------------------------------------------------------

CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
# A refusal has to be about the passages or about answering. "X has not been implemented in
# available tools" is an ordinary answer.
PASSAGES = r"(?:passages?|text|context|documents?|excerpts?|(?:provided|given) information)"
SAY = (
    r"(?:contain|provide|mention|include|specify|state|discuss|address|answer|give|describe|explain|say|"
    r"indicate|offer|cover|report|define|have)"
)
SAID = (
    r"(?:contained|provided|mentioned|included|specified|stated|discussed|addressed|answered|given|described|"
    r"explained|found|available|present|reported|defined)"
)
ABSTAIN = re.compile(
    rf"\b{PASSAGES}\b[^.]{{0,40}}\b(?:do(?:es)? not|don't|doesn't|did not|cannot|can't)\s+(?:\w+\s+){{0,2}}{SAY}\b"
    rf"|\b{PASSAGES}\b[^.]*\bbut (?:it|they) (?:do(?:es)? not|don't|doesn't)\s+(?:\w+\s+){{0,2}}{SAY}\b"
    rf"|\b{PASSAGES}\b[^.]*\b(?:is|are|was|were) not (?:\w+ ){{0,2}}{SAID}\.?$"
    rf"|\b(?:none|neither) of the (?:\w+ )?{PASSAGES}\b"
    rf"|\bno (?:\w+ ){{0,3}}(?:information|mention|answer|details?)\b[^.]*\b{PASSAGES}\b"
    rf"|\b{PASSAGES}\b[^.]{{0,40}}\b(?:no|lacks?) (?:\w+ ){{0,3}}(?:information|mention|answer|details?)\b"
    rf"|\bnot (?:\w+ ){{0,2}}{SAID}\b[^.]*\b(?:in|by|from|within) (?:\w+ ){{0,3}}{PASSAGES}\b"
    r"|\bI (?:cannot|can't|could not|am unable to|do not know|don't know)\b"
    r"|\b(?:question )?(?:cannot|can't|could not) be (?:answered|determined)\b",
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


def is_grounded(answerable, abstained, cited, gold):
    """Headline metric: cite exactly the gold passage, or abstain if the question is unanswerable."""
    return not abstained and cited == gold if answerable else abstained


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


def score_example(example, output, reference=None, abstained=None):
    """Score one model output against one dataset example. Refusals are detected unless given."""
    reference = reference or example["messages"][-1]["content"]
    abstained = is_abstention(output) if abstained is None else abstained
    row = {
        "id": example["id"],
        "answerable": example["answerable"],
        "abstained": abstained,
        "grounded": is_grounded(
            example["answerable"], abstained, parse_citations(output), set(example["gold_passage_ids"])
        ),
        "format_valid": format_valid(output, abstained),
        "n_words": len(normalise(output)),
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
        "grounded_accuracy": mean(r["grounded"] for r in rows),
        **{m: mean(r.get(m) for r in rows) for m in answer_metrics},
        **abstention_rates(rows),
        "format_validity": mean(r["format_valid"] for r in rows),
        "median_words": median(r["n_words"] for r in rows),
    }


def load_verified():
    """Hand-checked test examples from review.py, as {id: corrected answer or None}."""
    path = DATA_DIR / "review_test.jsonl"
    if not path.exists():
        return {}
    return {r["id"]: r.get("answer") for r in read_jsonl(path) if r["verdict"] != "reject"}
