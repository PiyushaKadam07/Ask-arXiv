"""Long context vs chunked retrieval for questions about one paper.

1. Pick 10 papers from the sample and download their PDFs.
2. For each, Gemini reads the full text and writes 5 detailed questions whose answers are
   NOT in the abstract, with the answer and the page it's on.
3. Answer every question twice: with the whole paper (long context), and with only the
   5 best-matching chunks (chunked retrieval).
4. A separate Gemini call judges each answer against the reference answer.

Progress is saved after every step in data/context_eval/, so if the free tier runs out
halfway, run the same command again later and it carries on where it stopped.

  python compare_context.py
"""
import json
import os
import random
import time

from google import genai
from google.genai import types
from pydantic import BaseModel

import chunks as chunked
from answer import MODELS, gemini
from paper import INSTRUCTIONS, NOT_IN_PAPER, PaperError, cited_pages, fetch_pages
from paper import build_prompt as long_prompt
from search import DATA, fastembed_model, load_papers

OUT = DATA / "context_eval"
PAPERS, QUESTIONS_PER_PAPER, SEED = 10, 5, 11
PAUSE = 6  # seconds between Gemini calls, to stay under the free tier's per-minute limits


class PaperQuestion(BaseModel):
    question: str
    answer: str
    page: int


class Verdict(BaseModel):
    correct: bool
    reason: str


QUESTION_INSTRUCTIONS = f"""You write test questions about one research paper, given page by page.
Write {QUESTIONS_PER_PAPER} questions that a reader might ask after skimming the abstract.

- Each answer must be stated in the paper's main text, NOT in the title or abstract: details like
  datasets, model sizes, hyperparameters, specific results, comparisons, ablations or limitations.
- Each question must have one short, clear answer (a fact or number), on a single page.
- Give the page number from the [Page N] labels where the answer appears.
- Spread the questions across different parts of the paper."""

JUDGE_INSTRUCTIONS = """You grade answers to questions about a research paper.
You get the question, a reference answer, and a candidate answer.
The candidate is correct if it states the same key fact or number as the reference, even if worded
differently or with extra detail. It is incorrect if it is wrong, misses the key fact, or says the
paper doesn't say. Ignore page citations."""


def structured(client: genai.Client, prompt: str, instructions: str, schema):
    """One Gemini call that must return JSON in the given shape, trying each model in turn."""
    config = types.GenerateContentConfig(
        system_instruction=instructions, temperature=0, response_mime_type="application/json", response_schema=schema
    )
    for model in MODELS:
        for attempt in range(3):
            try:
                return client.models.generate_content(model=model, contents=prompt, config=config).parsed
            except Exception as err:
                print(f"    {model} failed ({err.__class__.__name__}), waiting", flush=True)
                time.sleep(10 * (attempt + 1))
    raise RuntimeError("Every model failed. Wait a while (the free tier resets daily) and run this again.")


def load(name, default):
    path = OUT / name
    return json.loads(path.read_text()) if path.exists() else default


def save(name, value):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(value, indent=2))


def pick_papers() -> dict[str, tuple[str, ...]]:
    """Random recent papers whose PDFs download and have a sensible length (6 to 30 pages)."""
    candidates = [p for p in load_papers() if p["id"][:2] >= "20"]  # 2020 onwards
    random.Random(SEED).shuffle(candidates)
    chosen = {}
    for paper in candidates:
        try:
            pages = fetch_pages(paper["id"])
        except PaperError:
            continue
        if 6 <= len(pages) <= 30:
            chosen[paper["id"]] = pages
            print(f"  {paper['id']}  {len(pages)} pages  {paper['title'][:70]}", flush=True)
        time.sleep(3)  # arXiv asks automated tools to wait between downloads
        if len(chosen) == PAPERS:
            return chosen
    raise RuntimeError("Couldn't find enough readable papers.")


def main():
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"].strip())
    print("1. Picking papers")
    ids = load("papers.json", None)
    papers = {i: fetch_pages(i) for i in ids} if ids else pick_papers()
    save("papers.json", list(papers))

    print("2. Writing questions from the full text")
    questions = load("questions.json", [])
    for arxiv_id, pages in papers.items():
        if any(q["paper"] == arxiv_id for q in questions):
            continue
        prompt, _ = long_prompt("(write the test questions)", pages)
        written = structured(client, prompt, QUESTION_INSTRUCTIONS, list[PaperQuestion])
        questions += [{"paper": arxiv_id, **q.model_dump()} for q in written[:QUESTIONS_PER_PAPER]]
        save("questions.json", questions)
        print(f"  {arxiv_id}: {len(written)} questions", flush=True)
        time.sleep(PAUSE)

    print("3. Answering each question both ways, and judging the answers")
    embed = fastembed_model()
    chunk_index = {}
    generate = gemini(client, instructions=INSTRUCTIONS)
    results = load("results.json", [])
    done = {(r["paper"], r["question"], r["method"]) for r in results}

    for n, q in enumerate(questions, start=1):
        pages = papers[q["paper"]]
        for method in ("long context", "chunked"):
            if (q["paper"], q["question"], method) in done:
                continue
            if method == "long context":
                prompt, _ = long_prompt(q["question"], pages)
            else:
                if q["paper"] not in chunk_index:
                    chunk_index[q["paper"]] = chunked.ChunkSearcher(chunked.split_pages(pages), embed)
                prompt = chunked.build_prompt(q["question"], chunk_index[q["paper"]].top(q["question"]))

            start = time.perf_counter()
            text, model = generate(prompt)
            seconds = time.perf_counter() - start
            time.sleep(PAUSE)

            verdict = structured(
                client,
                f"Question: {q['question']}\nReference answer: {q['answer']}\nCandidate answer: {text}",
                JUDGE_INSTRUCTIONS,
                Verdict,
            )
            time.sleep(PAUSE)

            results.append({
                "paper": q["paper"], "question": q["question"], "method": method,
                "answer": text, "model": model, "correct": verdict.correct, "reason": verdict.reason,
                "right_page": q["page"] in cited_pages(text),
                "said_not_in_paper": text.startswith(NOT_IN_PAPER.rstrip(".")),
                "prompt_tokens": generate.prompt_tokens, "seconds": round(seconds, 2),
            })
            save("results.json", results)
        print(f"  {n} / {len(questions)} questions", flush=True)

    summary = summarize(results)
    save("summary.json", summary)
    print_table(summary)


def summarize(results: list[dict]) -> dict:
    summary = {}
    for method in ("long context", "chunked"):
        rows = [r for r in results if r["method"] == method]
        if not rows:
            continue
        average = lambda key: sum(r[key] for r in rows) / len(rows)
        summary[method] = {
            "questions": len(rows),
            "accuracy": round(100 * average("correct"), 1),
            "right_page": round(100 * average("right_page"), 1),
            "said_not_in_paper": round(100 * average("said_not_in_paper"), 1),
            "prompt_tokens": round(average("prompt_tokens")),
            "seconds": round(average("seconds"), 1),
        }
    return summary


def print_table(summary: dict):
    print(f"\n{'':14} {'accuracy':>9} {'right page':>11} {'no answer':>10} {'tokens':>8} {'seconds':>8}")
    for method, s in summary.items():
        print(f"{method:14} {s['accuracy']:8.1f}% {s['right_page']:10.1f}% {s['said_not_in_paper']:9.1f}% "
              f"{s['prompt_tokens']:8,} {s['seconds']:8.1f}")


if __name__ == "__main__":
    main()