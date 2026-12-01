import numpy as np

from chunks import ChunkSearcher, build_prompt, split_pages
from compare_context import summarize

PAGES = (
    "Introduction. We study graph neural networks for worms. " * 10,
    "Datasets. We use the Kato dataset with 5 worms and the Nichols dataset with 21 worms. " * 3,
    "Results. The GNN reaches 97.7% accuracy on unseen worms. " * 5,
)


def test_chunks_remember_their_page_and_overlap():
    chunks = split_pages(PAGES, size=200, overlap=50)
    assert {c["page"] for c in chunks} == {1, 2, 3}
    assert all(len(c["text"]) <= 200 for c in chunks)
    first, second = chunks[0]["text"], chunks[1]["text"]
    assert first[-30:].strip()[:10] in second  # the end of one chunk repeats at the start of the next


def test_chunks_end_at_sentences_when_possible():
    chunks = split_pages(PAGES, size=200, overlap=50)
    assert sum(c["text"].endswith(".") for c in chunks) >= len(chunks) - 3


def fake_embed(texts):
    # one dimension per topic word, so "datasets" questions land near the datasets chunk
    words = ["dataset", "accuracy", "introduction"]
    return np.array([[t.lower().count(w) + 1e-3 for w in words] for t in texts], dtype=np.float32)


def test_chunk_search_finds_the_page_with_the_answer():
    chunks = split_pages(PAGES, size=300, overlap=50)
    top = ChunkSearcher(chunks, fake_embed).top("which dataset do they use?", k=2)
    assert 2 in {c["page"] for c in top}  # top() returns chunks in the paper's order, not by score
    prompt = build_prompt("which dataset?", top)
    assert prompt.startswith("Paper text") and "[Page 2]" in prompt and prompt.endswith("Question: which dataset?")


def test_summary_averages_each_method():
    rows = [
        {"method": "long context", "correct": True, "right_page": True, "said_not_in_paper": False, "prompt_tokens": 20000, "seconds": 6.0},
        {"method": "long context", "correct": False, "right_page": True, "said_not_in_paper": False, "prompt_tokens": 22000, "seconds": 8.0},
        {"method": "chunked", "correct": True, "right_page": False, "said_not_in_paper": False, "prompt_tokens": 1500, "seconds": 2.0},
    ]
    s = summarize(rows)
    assert s["long context"]["accuracy"] == 50.0 and s["long context"]["prompt_tokens"] == 21000
    assert s["chunked"]["right_page"] == 0.0 and s["chunked"]["seconds"] == 2.0python -c "
import json
for q in json.load(open('data/context_eval/questions.json'))[:8]:
    print(f\"{q['question']}\n   -> {q['answer']}  (p. {q['page']})\n\")"