"""Shared prompt format and file helpers. The same prompt is used for data, training and eval."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
OUTPUTS_DIR = ROOT / "outputs"

# Same family as the app's qwen2.5:7b, Apache-2.0, 1.5B parameters.
STUDENT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
TOP_K = 5
SEED = 42
# The *_hard sets hold unanswerable questions whose passages come from the same paper.
EVAL_SPLITS = ["val", "val_hard", "test", "test_hard"]

SYSTEM_PROMPT = (
    "Answer using only the numbered passages. Cite passages like [1]. "
    "If the passages do not contain the answer, say so."
)
REFUSAL = "The passages do not contain the answer."


def build_messages(passages, question, answer=None):
    """Chat messages for one example. Leave out `answer` to get only the prompt."""
    numbered = "\n".join(f"[{i}] {' '.join(p.split())}" for i, p in enumerate(passages, 1))
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Passages:\n{numbered}\n\nQuestion: {question}"},
    ]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer})
    return messages


def load_tokenizer(model_name, **kwargs):
    """Load a tokenizer, adding a padding token if the model has none (Mistral 7B does not)."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, **kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.unk_token or tokenizer.eos_token
    return tokenizer


def prompt_is_prefix(tokenizer, messages):
    """Do the prompt's tokens match the start of the full conversation's tokens?"""
    prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(messages, tokenize=False)
    prompt_ids, full_ids = tokenizer([prompt, full], add_special_tokens=False)["input_ids"]
    return full_ids[: len(prompt_ids)] == prompt_ids


def adapt_to_template(tokenizer, examples):
    """Make training and inference prompts identical for this model's chat template.

    Mistral 7B's template drops the system prompt once an assistant turn follows, so the model
    would train without instructions it sees at inference. Moving them into the user turn fixes
    that. Models whose template is already consistent, such as Qwen, are left alone.
    """
    if not examples or prompt_is_prefix(tokenizer, examples[0]["messages"]):
        return examples
    adapted = []
    for e in examples:
        system, user, answer = e["messages"]
        merged = {"role": "user", "content": f"{system['content']}\n\n{user['content']}"}
        adapted.append({**e, "messages": [merged, answer]})
    if not all(prompt_is_prefix(tokenizer, e["messages"]) for e in adapted):
        raise ValueError("This model's chat template gives different prompts in training and inference.")
    return adapted


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
