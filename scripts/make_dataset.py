"""Build the fine-tuning dataset from the existing Chroma index, in stages:

  splits  assign each paper to train, val or test
  qa      a teacher model writes one question and answer per chunk (slow, resumable)
  build   run each question through the real retriever and assemble the chat examples
  hard    rebuild the unanswerable val and test questions with passages from the same paper
"""
import argparse
import json
import random
import re
import sys

from common import DATA_DIR, REFUSAL, ROOT, SEED, TOP_K, build_messages, read_jsonl, write_json, write_jsonl

TEACHER_MODEL = "qwen3.8"
N_VAL_DOCS = 5
N_TEST_DOCS = 7
TARGET_QA = {"train": 1500, "val": 200, "test": 250}
UNANSWERABLE_SHARE = 0.30


# --- Chunk 1: load the existing index ---------------------------------------------------------

def load_vectorstore():
    """Open the app's index with the app's embedding model. Retrieval itself is unchanged."""
    sys.path.insert(0, str(ROOT))
    from langchain_chroma import Chroma
    from langchain_huggingface import HuggingFaceEmbeddings

    import ingest

    return Chroma(
        collection_name=ingest.DEFAULT_COLLECTION_NAME,
        embedding_function=HuggingFaceEmbeddings(model_name=ingest.DEFAULT_EMBEDDING_MODEL),
        persist_directory=str(ROOT / ingest.DEFAULT_PERSIST_DIR),
    )


def is_usable(text):
    """Skip very short chunks and reference lists, which make poor questions."""
    years = len(re.findall(r"\b(?:19|20)\d{2}\b", text))
    return len(text) >= 400 and years < 6


def load_chunks(vectorstore):
    raw = vectorstore.get(include=["documents", "metadatas"])
    if not raw["ids"]:
        sys.exit("The index is empty. Run ingest.py first.")
    rows = zip(raw["ids"], raw["documents"], raw["metadatas"])
    return [{"chunk_id": i, "text": t, "source": m["source"], "page": m.get("page")} for i, t, m in rows]


# --- Chunk 2: split by document ---------------------------------------------------------------

def split_documents(doc_ids, n_val, n_test, seed):
    """Assign every document to exactly one split.

    Returns {"train": [...], "val": [...], "test": [...]}.
    """
    docs = sorted(doc_ids)
    random.Random(seed).shuffle(docs)
    return {
        "val": docs[:n_val],
        "test": docs[n_val : n_val + n_test],
        "train": docs[n_val + n_test :],
    }


# --- Chunk 3: teacher writes questions and answers --------------------------------------------

TEACHER_PROMPT = """Below is a passage from a scientific paper. Write one question that the passage answers.

Rules:
- The question must make sense without seeing the passage. Name the specific method, brain region, model or finding.
- Never write "the passage", "this study", "the authors", "the figure" or similar.
- The answer must be one short sentence, supported entirely by the passage. Do not add citations.
- "quote" must be copied word for word from the passage and must contain the evidence for the answer.
- If the passage has no clear factual content (for example references, affiliations or garbled text), set "usable" to false.

Passage:
{passage}"""

QA_SCHEMA = {
    "type": "object",
    "properties": {
        "usable": {"type": "boolean"},
        "question": {"type": "string"},
        "answer": {"type": "string"},
        "quote": {"type": "string"},
    },
    "required": ["usable", "question", "answer", "quote"],
}
VAGUE = re.compile(
    r"\b(?:the|this|these|our) (?:passages?|text|stud(?:y|ies)|authors?|papers?|figures?|excerpt|experiments?)\b", re.I
)


def squash(text):
    return re.sub(r"\W+", "", text).lower()


def reject_reason(qa, chunk_text):
    """Quality control: return why a teacher example should be dropped, or None to keep it."""
    if not qa["usable"]:
        return "teacher_unusable"
    if len(qa["question"]) < 15 or len(qa["answer"]) < 3:
        return "too_short"
    if VAGUE.search(qa["question"]):
        return "not_standalone"
    if len(squash(qa["quote"])) < 20 or squash(qa["quote"]) not in squash(chunk_text):
        return "quote_not_in_passage"
    return None


def ask_teacher(chunk_text, seed):
    import ollama

    reply = ollama.chat(
        model=TEACHER_MODEL,
        messages=[{"role": "user", "content": TEACHER_PROMPT.format(passage=chunk_text)}],
        format=QA_SCHEMA,
        think=False,  # reasoning would use up num_predict before the answer
        options={"temperature": 0.3, "seed": seed, "num_ctx": 4096, "num_predict": 400},
    )
    return json.loads(reply["message"]["content"])


def generate_qa(chunks, split, target):
    """Append QA pairs to data/qa_<split>.jsonl. Rerunning continues where it stopped."""
    from tqdm import tqdm

    path = DATA_DIR / f"qa_{split}.jsonl"
    done = read_jsonl(path) if path.exists() else []
    seen = {r["chunk_id"] for r in done}
    kept = sum(r["rejected"] is None for r in done)
    pool = sorted((c for c in chunks if is_usable(c["text"])), key=lambda c: c["chunk_id"])
    random.Random(SEED).shuffle(pool)

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f, tqdm(total=target, initial=kept, desc=split) as bar:
        for chunk in pool:
            if kept >= target:
                break
            if chunk["chunk_id"] in seen:
                continue
            try:
                qa = ask_teacher(chunk["text"], SEED)
            except json.JSONDecodeError:
                qa = {"usable": False, "question": "", "answer": "", "quote": ""}
            row = {**chunk, **qa, "rejected": reject_reason(qa, chunk["text"])}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if row["rejected"] is None:
                kept += 1
                bar.update()
    if kept < target:
        print(f"Warning: {split} ran out of chunks with {kept} of {target} examples.")


# --- Chunk 4: real retrieval, then assemble the five passages ---------------------------------

def retrieve(vectorstore, question, sources):
    """The app's similarity search, limited to `sources` so passages never cross splits."""
    docs = vectorstore.similarity_search(question, k=TOP_K, filter={"source": {"$in": sources}})
    return [d.page_content for d in docs]


def build_passages(retrieved, gold, answerable, rng):
    """Turn retrieved chunks into the final numbered context.

    retrieved:  chunk texts, best match first (may or may not contain `gold`)
    gold:       text of the chunk the question was written from
    answerable: if False, `gold` must not be in the context
    rng:        a random.Random to use for all randomness

    Returns (passages, gold_passage_ids). Ids are 1-based to match "[1]" in the prompt.
    Keep len(passages) == len(retrieved), and do not modify `retrieved` in place.
    """
    passages = list(retrieved)
    if answerable and gold not in passages:
        passages[-1] = gold
    rng.shuffle(passages)
    gold_ids = [passages.index(gold) + 1] if answerable else []
    return passages, gold_ids


def build_split(vectorstore, split, doc_names):
    qa_rows = [r for r in read_jsonl(DATA_DIR / f"qa_{split}.jsonl") if r["rejected"] is None]
    qa_rows = qa_rows[: TARGET_QA[split]]
    rng = random.Random(f"{SEED}-{split}")
    n_unanswerable = round(len(qa_rows) * UNANSWERABLE_SHARE)
    unanswerable = set(rng.sample(range(len(qa_rows)), n_unanswerable))
    doc_id_of = {name: doc_id for doc_id, name in doc_names.items()}

    examples = []
    for i, qa in enumerate(qa_rows):
        answerable = i not in unanswerable
        # For unanswerable questions, retrieve from the split's *other* papers. A neighbouring
        # chunk of the same paper could easily still contain the answer.
        sources = [s for s in doc_id_of if answerable or s != qa["source"]]
        retrieved = retrieve(vectorstore, qa["question"], sources)
        passages, gold_ids = build_passages(retrieved, qa["text"], answerable, rng)
        answer = f"{qa['answer'].strip()} [{gold_ids[0]}]" if answerable else REFUSAL
        doc_id = doc_id_of[qa["source"]]
        examples.append({
            "id": f"{doc_id}_{split}_q{i}",
            "doc_id": doc_id,
            "answerable": answerable,
            "gold_passage_ids": gold_ids,
            "gold_retrieved_rank": retrieved.index(qa["text"]) + 1 if qa["text"] in retrieved else None,
            "messages": build_messages(passages, qa["question"], answer),
        })
    write_jsonl(DATA_DIR / f"{split}.jsonl", examples)

    able = [e for e in examples if e["answerable"]]
    hits = sum(e["gold_retrieved_rank"] is not None for e in able)
    print(f"{split}: {len(examples)} examples, {n_unanswerable} unanswerable, "
          f"retriever found the gold chunk for {hits}/{len(able)} answerable questions")


# --- Chunk 5: harder unanswerable questions ---------------------------------------------------

JUDGE_PROMPT = """Could a reader answer the question using only the passage below?

Question: {question}
Known answer: {answer}

Passage:
{passage}

Reply true if the passage states or clearly implies the known answer, or any other reasonable answer to the question.
Reply false if the passage is only about a related topic."""
JUDGE_SCHEMA = {"type": "object", "properties": {"answers": {"type": "boolean"}}, "required": ["answers"]}


def passage_answers(qa, passage):
    """Ask the teacher whether a passage still answers the question."""
    import ollama

    prompt = JUDGE_PROMPT.format(question=qa["question"], answer=qa["answer"], passage=passage)
    reply = ollama.chat(
        model=TEACHER_MODEL,
        messages=[{"role": "user", "content": prompt}],
        format=JUDGE_SCHEMA,
        think=False,
        options={"temperature": 0, "seed": SEED, "num_ctx": 4096, "num_predict": 20},
    )
    return json.loads(reply["message"]["content"])["answers"]


def pick_hard_passages(candidates, qa, answers, k=TOP_K):
    """The k best-ranked candidates that do not answer the question, or None if there are too few.

    candidates: chunk texts from the same paper, best match first
    answers:    function (qa, passage) -> bool
    """
    chosen = []
    for text in candidates:
        if text == qa["text"] or squash(qa["quote"]) in squash(text) or text in chosen:
            continue
        if not answers(qa, text):
            chosen.append(text)
        if len(chosen) == k:
            return chosen
    return None


def build_hard(vectorstore, split):
    """Write data/<split>_hard.jsonl from the questions that are unanswerable in data/<split>.jsonl."""
    from concurrent.futures import ThreadPoolExecutor

    from tqdm import tqdm

    qa_rows = [r for r in read_jsonl(DATA_DIR / f"qa_{split}.jsonl") if r["rejected"] is None]
    originals = [e for e in read_jsonl(DATA_DIR / f"{split}.jsonl") if not e["answerable"]]
    questions = [qa_rows[int(e["id"].rsplit("_q", 1)[1])] for e in originals]
    candidates = [
        [d.page_content for d in vectorstore.similarity_search(qa["question"], k=25, filter={"source": qa["source"]})]
        for qa in tqdm(questions, desc="retrieving")
    ]

    def screen(qa, texts):
        # The judge should say that the source passage answers its own question. If not, it
        # cannot be trusted to screen the other passages for this question.
        if not passage_answers(qa, qa["text"]):
            return "judge_missed_source"
        return pick_hard_passages(texts, qa, passage_answers) or "too_few_passages"

    # Several requests at once; Ollama queues them if it is not set up to run in parallel.
    with ThreadPoolExecutor(4) as pool:
        results = list(tqdm(pool.map(screen, questions, candidates), total=len(questions), desc=f"{split}_hard"))

    rng = random.Random(f"{SEED}-{split}-hard")
    examples = []
    for original, qa, passages in zip(originals, questions, results):
        if isinstance(passages, str):
            continue
        rng.shuffle(passages)
        examples.append({
            "id": original["id"].replace("_q", "_hard_q"),
            "doc_id": original["doc_id"],
            "answerable": False,
            "gold_passage_ids": [],
            "gold_retrieved_rank": None,
            "messages": build_messages(passages, qa["question"], REFUSAL),
        })
    write_jsonl(DATA_DIR / f"{split}_hard.jsonl", examples)
    print(f"{split}_hard: kept {len(examples)} of {len(originals)} questions; dropped "
          f"{results.count('judge_missed_source')} because the judge missed the source passage and "
          f"{results.count('too_few_passages')} because too few passages were left")


# --- Command line -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["splits", "qa", "build", "hard"])
    parser.add_argument("--limit", type=int, help="qa only: stop at this many examples per split, for a trial run")
    args = parser.parse_args()

    vectorstore = load_vectorstore()
    chunks = load_chunks(vectorstore)
    splits_path = DATA_DIR / "splits.json"

    if args.stage == "splits":
        if splits_path.exists():
            sys.exit(f"{splits_path} already exists. Changing splits after generating data leaks test papers.")
        names = {f"doc{i:02d}": s for i, s in enumerate(sorted({c["source"] for c in chunks}))}
        splits = split_documents(list(names), N_VAL_DOCS, N_TEST_DOCS, SEED)
        write_json(splits_path, {"seed": SEED, "splits": {s: {d: names[d] for d in ids} for s, ids in splits.items()}})
        print({s: len(ids) for s, ids in splits.items()})
        return

    if not splits_path.exists():
        sys.exit("Run the 'splits' stage first.")
    splits = json.loads(splits_path.read_text(encoding="utf-8"))["splits"]
    for split, doc_names in splits.items():
        if args.stage == "hard":
            if split != "train":
                build_hard(vectorstore, split)
        elif args.stage == "qa":
            sources = set(doc_names.values())
            target = min(args.limit or TARGET_QA[split], TARGET_QA[split])
            generate_qa([c for c in chunks if c["source"] in sources], split, target)
        else:
            build_split(vectorstore, split, doc_names)


if __name__ == "__main__":
    main()
