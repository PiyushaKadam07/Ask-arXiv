"""Ask questions about one arXiv paper, using its full text, not just the abstract.

The paper's PDF is downloaded from arxiv.org and its text is read page by page.
The whole paper goes to Gemini in one prompt (long context), with each page labelled,
so the answer can say which page every statement comes from.

  python paper.py 2306.08656 "summarize this paper"
  python paper.py https://arxiv.org/abs/2306.08656 "what datasets do they use?"
"""
import io
import re
from functools import lru_cache

import httpx
from pypdf import PdfReader

# New-style IDs (2306.08656, 2306.08656v2) and old-style ones (cs/0112017, math.CO/0601001)
ID_PATTERN = re.compile(r"(\d{4}\.\d{4,5}(?:v\d+)?|[a-z-]+(?:\.[A-Z]{2})?/\d{7}(?:v\d+)?)")
MAX_PDF_BYTES = 25_000_000
MAX_PAGES = 40
MAX_CHARS = 250_000  # about 60,000 tokens; longer papers are cut off after this

INSTRUCTIONS = """You answer questions about one research paper using only its text, which you are
given page by page.

- Base every statement on the paper. Don't add facts from memory or from other papers.
- After each statement, say which page it comes from, like (p. 4) or (pp. 6-7).
- If the paper doesn't say, answer "The paper doesn't say." and, if it helps, say what it
  does cover that's closest.
- For a summary, cover the problem, the method, the main results with numbers, and the
  limitations, in short paragraphs.
- Use plain language. Keep answers under 250 words unless asked for more detail."""

NOT_IN_PAPER = "The paper doesn't say."


class PaperError(Exception):
    """Something the visitor can fix or should know about, like a wrong ID."""


def parse_id(text: str) -> str:
    """Find the arXiv ID in an ID or a link (abs/ or pdf/)."""
    match = ID_PATTERN.search(text.strip())
    if not match:
        raise PaperError("That doesn't look like an arXiv ID or link, e.g. 2306.08656.")
    return match.group(1)


def clean(text: str) -> str:
    text = re.sub(r"-\n(?=[a-z])", "", text)  # re-join words hyphenated across lines
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def read_pdf(data: bytes) -> list[str]:
    try:
        reader = PdfReader(io.BytesIO(data))
        return [clean(page.extract_text() or "") for page in reader.pages[:MAX_PAGES]]
    except Exception as err:
        raise PaperError("Couldn't read this paper's PDF.") from err


@lru_cache(maxsize=32)  # asking several questions about one paper only downloads it once
def fetch_pages(arxiv_id: str) -> tuple[str, ...]:
    # The host is fixed and the ID is checked by parse_id, so visitors can't make us fetch other sites.
    url = f"https://arxiv.org/pdf/{arxiv_id}"
    headers = {"User-Agent": "AskArxiv/1.0 (https://github.com/PiyushaKadam07/Ask-arXiv)"}
    try:
        response = httpx.get(url, headers=headers, follow_redirects=True, timeout=30)
    except httpx.HTTPError as err:
        raise PaperError("Couldn't reach arxiv.org. Please try again in a minute.") from err
    if response.status_code == 404:
        raise PaperError(f"arXiv has no paper with the ID {arxiv_id}.")
    if response.status_code != 200 or not response.content.startswith(b"%PDF"):
        raise PaperError("arXiv didn't return a PDF for this paper. Some papers are only available as source files.")
    if len(response.content) > MAX_PDF_BYTES:
        raise PaperError("This PDF is too large to read.")
    pages = read_pdf(response.content)
    if sum(len(p) for p in pages) < 500:
        raise PaperError("This PDF has almost no text to read. It may be scanned images.")
    return tuple(pages)


def build_prompt(question: str, pages: tuple[str, ...]) -> tuple[str, bool]:
    """Label each page so Gemini can cite it. Returns the prompt and whether it was cut short."""
    parts, used, truncated = [], 0, False
    for number, text in enumerate(pages, start=1):
        if used + len(text) > MAX_CHARS:
            truncated = True
            break
        parts.append(f"[Page {number}]\n{text}")
        used += len(text)
    return "Paper text:\n\n" + "\n\n".join(parts) + f"\n\nQuestion: {question}", truncated


def cited_pages(text: str) -> list[int]:
    """Pages cited as (p. 4), (pp. 6-7) or (pp. 2, 5)."""
    pages = set()
    for group in re.findall(r"\(pp?\.\s*([\d\s,\-–]+)\)", text):
        for part in re.split(r"\s*,\s*", group.strip()):
            ends = [int(n) for n in re.split(r"\s*[-–]\s*", part) if n.isdigit()]
            if ends:
                pages.update(range(ends[0], ends[-1] + 1))
    return sorted(pages)


def ask_paper(paper: str, question: str, generate, fetch=fetch_pages) -> dict:
    arxiv_id = parse_id(paper)
    pages = fetch(arxiv_id)
    prompt, truncated = build_prompt(question, pages)
    text, model = generate(prompt)
    cited = cited_pages(text)
    return {
        "id": arxiv_id,
        "url": f"https://arxiv.org/abs/{arxiv_id}",
        "answer": text,
        "pages": len(pages),
        "cited_pages": cited,
        "bad_citations": [p for p in cited if p > len(pages)],  # should always be empty
        "truncated": truncated,
        "model": model,
        "not_in_paper": text.startswith(NOT_IN_PAPER.rstrip(".")),
    }


if __name__ == "__main__":
    import sys

    from answer import gemini

    if len(sys.argv) < 3:
        sys.exit('usage: python paper.py <arXiv ID or link> "<question>"')
    result = ask_paper(sys.argv[1], " ".join(sys.argv[2:]), gemini(instructions=INSTRUCTIONS))
    print(f"\n{result['answer']}\n")
    print(f"{result['url']}  ·  {result['pages']} pages  ·  cited pages {result['cited_pages']}  ·  {result['model']}")
    if result["truncated"]:
        print("Note: the paper was long, so only the first part was read.")
