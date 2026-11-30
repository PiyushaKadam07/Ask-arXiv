import pytest
from fpdf import FPDF

from paper import PaperError, ask_paper, build_prompt, cited_pages, parse_id, read_pdf


@pytest.mark.parametrize("text, expected", [
    ("2306.08656", "2306.08656"),
    ("2306.08656v2", "2306.08656v2"),
    ("https://arxiv.org/abs/2306.08656", "2306.08656"),
    ("https://arxiv.org/pdf/2306.08656v1.pdf", "2306.08656v1"),
    ("cs/0112017", "cs/0112017"),
    ("  1412.7584 ", "1412.7584"),
])
def test_parse_id_accepts_ids_and_links(text, expected):
    assert parse_id(text) == expected


def test_parse_id_rejects_other_text():
    with pytest.raises(PaperError):
        parse_id("https://example.com/my-file")


def make_pdf(pages: list[str]) -> bytes:
    pdf = FPDF()
    pdf.set_font("Helvetica", size=11)
    for text in pages:
        pdf.add_page()
        pdf.multi_cell(0, 6, text)
    return bytes(pdf.output())


def test_read_pdf_keeps_pages_separate():
    pages = read_pdf(make_pdf(["We propose a new model.", "It reaches 91% accuracy on CIFAR-10."]))
    assert len(pages) == 2
    assert "91% accuracy" in pages[1]


def test_read_pdf_reports_broken_files():
    with pytest.raises(PaperError):
        read_pdf(b"not a pdf")


def test_prompt_labels_pages_and_cuts_long_papers(monkeypatch):
    prompt, truncated = build_prompt("why?", ("intro", "method"))
    assert "[Page 1]\nintro" in prompt and "[Page 2]\nmethod" in prompt and not truncated

    monkeypatch.setattr("paper.MAX_CHARS", 10)
    prompt, truncated = build_prompt("why?", ("12345678", "too much"))
    assert truncated and "[Page 2]" not in prompt


def test_cited_pages_reads_single_pages_ranges_and_lists():
    assert cited_pages("A (p. 4). B (pp. 6-7). C (pp. 2, 9). D (pp. 10–11).") == [2, 4, 6, 7, 9, 10, 11]


def test_ask_paper_returns_answer_with_page_details():
    fake_fetch = lambda arxiv_id: ("Abstract and intro.", "Results: 91% accuracy.")
    fake_llm = lambda prompt: ("It reaches 91% accuracy (p. 2), see also (p. 9).", "fake")
    result = ask_paper("https://arxiv.org/abs/2306.08656", "results?", fake_llm, fetch=fake_fetch)
    assert result["id"] == "2306.08656"
    assert result["cited_pages"] == [2, 9]
    assert result["bad_citations"] == [9]  # the paper only has 2 pages
    assert result["not_in_paper"] is False
