"""The chunked way to answer questions about one paper, to compare with long context.

Instead of sending the whole paper, cut it into small overlapping pieces (chunks),
find the few that best match the question with the same hybrid search as the main app,
and send only those to Gemini, each still labelled with its page.
"""
import re

import numpy as np

from search import Embedder, Searcher

CHUNK_CHARS = 1200  # roughly 250-300 words
OVERLAP = 200  # so a sentence cut at the edge of one chunk is whole in the next


def split_pages(pages: tuple[str, ...], size: int = CHUNK_CHARS, overlap: int = OVERLAP) -> list[dict]:
    """Cut each page into overlapping pieces, remembering which page each came from.
    Pieces end at a sentence or line break where possible, not in the middle of a word."""
    chunks = []
    for number, text in enumerate(pages, start=1):
        start = 0
        while start < len(text):
            end = min(start + size, len(text))
            if end < len(text):
                cut = max(text.rfind(". ", start + size // 2, end), text.rfind("\n", start + size // 2, end))
                if cut > start:
                    end = cut + 1
            piece = text[start:end].strip()
            if piece:
                chunks.append({"page": number, "text": piece})
            if end >= len(text):
                break
            start = max(end - overlap, start + 1)
    return chunks


class ChunkSearcher:
    """Hybrid search (BM25 + embeddings) over one paper's chunks, reusing the main Searcher."""

    def __init__(self, chunks: list[dict], embed: Embedder):
        self.chunks = chunks
        records = [{"id": str(i), "title": f"Page {c['page']}", "abstract": c["text"]} for i, c in enumerate(chunks)]
        embeddings = embed([c["text"] for c in chunks])
        self.searcher = Searcher(records, np.asarray(embeddings), embed)

    def top(self, question: str, k: int = 5) -> list[dict]:
        found = self.searcher.hybrid(question, k=k, pool=20)
        return [self.chunks[i] for i in sorted(found)]  # keep the paper's order, so the text reads naturally


def build_prompt(question: str, chunks: list[dict]) -> str:
    """Same format as long context ([Page N] labels), so the two only differ in how much text is sent."""
    parts = [f"[Page {c['page']}]\n{c['text']}" for c in chunks]
    return "Paper text (only the parts that best match the question):\n\n" + "\n\n".join(parts) + f"\n\nQuestion: {question}"


def words(text: str) -> int:
    return len(re.findall(r"\S+", text))