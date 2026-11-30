"""Web server for Ask arXiv: the question page, plus /ask (search all papers)
and /paper (questions about one paper's full text).

  uvicorn app:app --port 8000
"""
import re
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from google.genai import errors as genai_errors

from answer import NO_ANSWER, answer, gemini
from paper import INSTRUCTIONS as PAPER_INSTRUCTIONS
from paper import PaperError, ask_paper, fetch_pages

PAGE = Path(__file__).parent / "static" / "index.html"
LIMIT, WINDOW = 10, 60  # questions per visitor per minute, to protect the free Gemini quota


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=300)


class PaperQuestion(BaseModel):
    paper: str = Field(min_length=4, max_length=200)  # an arXiv ID or link
    question: str = Field(min_length=3, max_length=300)


class RateLimiter:
    """Remembers when each visitor asked recently and turns them away after LIMIT per WINDOW."""

    def __init__(self, limit: int = LIMIT, window: float = WINDOW):
        self.limit, self.window = limit, window
        self.asked: dict[str, deque] = defaultdict(deque)

    def allow(self, visitor: str, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        times = self.asked[visitor]
        while times and now - times[0] > self.window:
            times.popleft()
        if len(times) >= self.limit:
            return False
        times.append(now)
        return True


def create_app(searcher=None, generate=None, paper_generate=None, fetch=fetch_pages) -> FastAPI:
    """Tests pass in a small searcher, fake LLMs and a fake PDF fetcher; the real app loads the real ones."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        from search import Searcher

        app.state.searcher = searcher or Searcher.load()  # about 5 s: papers, BM25, embedding model
        app.state.generate = generate or gemini()
        app.state.paper_generate = paper_generate or gemini(instructions=PAPER_INSTRUCTIONS)
        app.state.titles = {p["id"]: p["title"] for p in app.state.searcher.papers}
        yield

    app = FastAPI(title="Ask arXiv", lifespan=lifespan)
    limiter = RateLimiter()

    @app.get("/", include_in_schema=False)
    def page():
        return FileResponse(PAGE)

    @app.get("/health")
    def health():
        return {"status": "ok", "papers": len(app.state.searcher.papers)}

    def check_rate(request: Request):
        # Cloud Run puts the visitor's real address first in X-Forwarded-For
        visitor = request.headers.get("x-forwarded-for", request.client.host).split(",")[0].strip()
        if not limiter.allow(visitor):
            raise HTTPException(429, "You're asking very quickly. Please wait a minute and try again.")

    @app.post("/ask")
    def ask(body: Question, request: Request):
        check_rate(request)
        try:
            result = answer(body.question, app.state.searcher, app.state.generate)
        except RuntimeError as err:  # every Gemini model was busy
            raise HTTPException(503, str(err))
        except genai_errors.APIError as err:  # e.g. a bad API key; the details go to the server log
            print(f"Gemini error: {err}", flush=True)
            raise HTTPException(502, "The answer service isn't working right now. Please try again later.")
        result["refused"] = result["answer"].startswith(NO_ANSWER.rstrip("."))
        return result

    @app.post("/paper")
    def ask_about_paper(body: PaperQuestion, request: Request):
        check_rate(request)
        try:
            result = ask_paper(body.paper, body.question, app.state.paper_generate, fetch=fetch)
        except PaperError as err:  # wrong ID, missing paper, unreadable PDF...
            raise HTTPException(400, str(err))
        except RuntimeError as err:
            raise HTTPException(503, str(err))
        except genai_errors.APIError as err:
            print(f"Gemini error: {err}", flush=True)
            raise HTTPException(502, "The answer service isn't working right now. Please try again later.")
        # The title comes from our 20,000-paper sample when the paper is in it; otherwise the page shows the ID
        result["title"] = app.state.titles.get(re.sub(r"v\d+$", "", result["id"]))
        return result

    return app


app = create_app()