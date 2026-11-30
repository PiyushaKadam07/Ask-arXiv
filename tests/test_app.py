from fastapi.testclient import TestClient

from app import RateLimiter, create_app
from test_search import searcher  # the tiny 4-paper searcher


def fake_llm(prompt):
    if "robot" in prompt.lower().split("question:")[-1]:
        return "A camera guides the gripper [1].", "fake-model"
    return "The papers I found don't answer this; they cover graphs [1].", "fake-model"


def fake_paper_llm(prompt):
    if "GPU" in prompt.split("Question:")[-1]:
        return "The paper doesn't say. It reports results on CIFAR-10 (p. 2).", "fake-model"
    return "They reach 91% accuracy on CIFAR-10 (p. 2).", "fake-model"


def fake_fetch(arxiv_id):
    if arxiv_id == "9999.99999":
        from paper import PaperError
        raise PaperError("arXiv has no paper with the ID 9999.99999.")
    return ("We propose a smoothing method.", "Results: 91% accuracy on CIFAR-10.")


def client(generate=fake_llm):
    return TestClient(create_app(searcher, generate, fake_paper_llm, fake_fetch))


def test_page_and_health():
    with client() as c:
        assert "Ask arXiv" in c.get("/").text
        assert c.get("/health").json() == {"status": "ok", "papers": 4}


def test_ask_returns_answer_sources_and_refused_flag():
    with client() as c:
        body = c.post("/ask", json={"question": "how do robot grippers work?"}).json()
        assert body["answer"].endswith("[1].")
        assert body["refused"] is False
        assert body["sources"][0]["url"].startswith("https://arxiv.org/abs/")

        off_topic = c.post("/ask", json={"question": "best chocolate cake?"}).json()
        assert off_topic["refused"] is True


def test_rejects_empty_and_very_long_questions():
    with client() as c:
        assert c.post("/ask", json={"question": ""}).status_code == 422
        assert c.post("/ask", json={"question": "x" * 301}).status_code == 422


def test_busy_llm_gives_503_with_a_message():
    def busy(prompt):
        raise RuntimeError("Every Gemini model is busy right now.")

    with client(busy) as c:
        response = c.post("/ask", json={"question": "robot arms"})
        assert response.status_code == 503
        assert "busy" in response.json()["detail"]


def test_rate_limiter_allows_ten_a_minute_per_visitor():
    limiter = RateLimiter(limit=10, window=60)
    assert all(limiter.allow("a", now=t) for t in range(10))
    assert not limiter.allow("a", now=30)  # 11th within the minute
    assert limiter.allow("b", now=30)  # other visitors aren't affected
    assert limiter.allow("a", now=70)  # a minute later it's fine again

def test_paper_question_returns_answer_with_pages():
    with client() as c:
        body = c.post("/paper", json={"paper": "https://arxiv.org/abs/2306.08656", "question": "results?"}).json()
        assert body["id"] == "2306.08656"
        assert body["cited_pages"] == [2]
        assert body["pages"] == 2
        assert body["not_in_paper"] is False


def test_paper_question_says_when_the_paper_does_not_say():
    with client() as c:
        body = c.post("/paper", json={"paper": "2306.08656", "question": "what GPU did they use?"}).json()
        assert body["not_in_paper"] is True


def test_paper_errors_are_shown_to_the_visitor():
    with client() as c:
        wrong = c.post("/paper", json={"paper": "my favourite paper", "question": "summary?"})
        assert wrong.status_code == 400 and "arXiv ID" in wrong.json()["detail"]
        missing = c.post("/paper", json={"paper": "9999.99999", "question": "summary?"})
        assert missing.status_code == 400 and "no paper" in missing.json()["detail"]



def test_gemini_failure_gives_a_clear_502():
    from google.genai import errors

    def broken(prompt):
        raise errors.APIError(400, {"error": {"code": 400, "message": "Bad Request", "status": "X"}})

    with client(broken) as c:
        response = c.post("/ask", json={"question": "robot arms"})
        assert response.status_code == 502
        assert "isn't working" in response.json()["detail"]
