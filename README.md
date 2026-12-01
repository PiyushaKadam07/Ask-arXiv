# Ask arXiv

**[Try it live](https://ask-arxiv-610310613353.us-east1.run.app)**: ask a question about computer science research and get a short answer that cites the papers it came from. If nobody has used it for a while, the first question takes about 15 seconds while the server starts.

Ask arXiv is a retrieval-augmented generation (RAG) app with two modes:

- **Search all papers:** it finds the most relevant of 20,000 arXiv computer science papers with hybrid search, then has Gemini answer using only those papers, with numbered citations that link to arxiv.org. If the papers don't answer the question, it says so instead of making something up.
- **Ask about one paper:** give it any arXiv ID or link (or click *Ask about this paper* on a search result) and it reads the paper's **full PDF**, not just the abstract. You can ask for a summary or for details, and every statement cites the page it comes from, linked to that page of the PDF.

![Ask arXiv answering a question about differential privacy, with numbered citations and the five source papers](assets/screenshot.png)

## How it works

```
question ─► hybrid search over 20,000 papers ─► top 5 abstracts ─► Gemini ─► answer with [1] [2] citations
              ├─ keyword search (BM25)
              └─ meaning search (bge-small embeddings)
              combined with reciprocal rank fusion
```

1. **Finding papers.** Two searches run on every question.
   - **Keyword search (BM25)** is good at exact terms: model names, acronyms, rare words.
   - **Meaning search** turns the question and every paper into 384-number embeddings with [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) and finds the closest ones. It catches papers that use different words. For example, it found a paper that writes "oversmoothing" when the question said "over-smoothing", which keyword search treated as a different word.
   - **Reciprocal rank fusion** combines the two rankings. Each paper scores 1 / (60 + rank) from each list, so a paper near the top of both wins. It only uses ranks, so BM25 scores and cosine similarities never have to be put on the same scale.
2. **Answering.** The top 5 abstracts go to Gemini with instructions to use only those abstracts, cite every claim as [1] or [2, 4], and reply "The papers I found don't answer this." when they don't. Temperature is 0.2, to keep answers close to the sources.
3. **Checking the answer.** Any citation to a paper that wasn't given (like [7] when there were 5) is removed, so every link in an answer works. The page marks which sources were actually cited.
4. **Staying up.** The free Gemini models are sometimes overloaded. A busy model (503) or a used-up quota (429) is retried with exponential backoff, then the next model in the list takes over (3.5 Flash, then 3.5 Flash-Lite, then 3.1 Flash-Lite). Other errors, like a bad API key, fail straight away, because retrying won't help.

### Asking about one paper

1. **Getting the paper.** The server downloads the PDF from arxiv.org and pulls out the text page by page with pypdf, re-joining words that were hyphenated across lines. Only arxiv.org is ever contacted and the ID has to match the arXiv format, so visitors can't make the server fetch other addresses (server-side request forgery).
2. **Long context.** The whole paper goes to Gemini in one prompt, with every page labelled `[Page 1]`, `[Page 2]`… Gemini is told to use only the paper and to cite pages like (p. 4), and to say "The paper doesn't say." when it doesn't.
3. **Limits.** Papers are cut off after about 60,000 tokens (and 40 pages) so one long thesis can't use up the free quota, and the answer says when that happened. The last 32 papers stay in memory, so follow-up questions don't download the PDF again.

## How well does it work?

I built a test set of 199 questions. For 200 random papers, Gemini read the abstract and wrote one question that paper answers, without copying the title or using names the authors invented. Each question then has one known "right" paper. One question came back unusable and was dropped.

**Search** (`python evaluate.py`):

| Search | Recall@5 | MRR@10 |
|---|---|---|
| Keyword (BM25) | 96.0% | 0.927 |
| Meaning (embeddings) | 97.0% | 0.906 |
| **Hybrid** | **98.0%** | **0.959** |

Recall@5 is how often the right paper is in the top 5. MRR@10 rewards ranking it higher: 1 for first place, ½ for second, and so on.

**Answers** (`python evaluate.py --answers 50`):

| | |
|---|---|
| Cited the right paper, when search found it | 100% of 50 answers |
| Refused off-topic questions (recipes, sport, travel…) | 100% of 20 |

What the numbers say:

- **Hybrid is best on both measures.** Meaning search finds slightly more papers than keyword search, but keyword search ranks them higher when the question shares exact terms. Combining them gets the best of both.
- **The test is easier than real use.** The questions were written while reading the abstracts, so they reuse the abstracts' words, which is why keyword search alone scores 96%. Real users phrase things more loosely, so expect lower numbers in practice and a bigger advantage for meaning search. Also, only the paper a question came from counts as correct, even if another paper answers it too, so in that sense the scores are a lower bound.
- **A measurement bug I found:** the first run reported 90% refusals. When I looked at the two "failures", Gemini had refused both, but continued the sentence with a semicolon ("…don't answer this; instead…"), and my check required an exact match including the full stop. After fixing the check, refusals were 100%.

### Questions about one paper: long context vs chunked retrieval

The *Ask about one paper* mode sends the whole paper to Gemini (long context). The usual alternative in RAG systems is chunked retrieval: cut the paper into overlapping pieces of about 1,200 characters, find the 5 that best match the question with the same hybrid search, and send only those. I measured both (`python compare_context.py`).

**The test:** 10 random papers from the sample (6 to 30 pages each). For each one, Gemini read the full text and wrote 5 questions whose answers are in the main text but not in the abstract, with the answer and its page: things like a learning rate on page 15, a GraphSAGE fan-out of (25, 10), or the number of images in a dataset. Each of the 50 questions was answered both ways, with the same instructions and the same `[Page N]` labels, so the only difference was how much of the paper Gemini saw. A separate Gemini call then judged each answer against the reference answer (LLM-as-judge).

| | Accuracy | Cited the right page | Said "the paper doesn't say" | Prompt tokens | Seconds (mean / median) |
|---|---|---|---|---|---|
| **Long context** | **100%** | **92%** | 0% | 21,778 | 5.6 / 4.3 |
| **Chunked retrieval** | 90% | 88% | 8% | **1,789** | 5.2 / 3.9 |

What the numbers say:

- **Long context was right every time, at about 12× the tokens.** Chunked retrieval used 92% fewer tokens and still answered 90% correctly.
- **Chunked retrieval's misses were search misses, not made-up answers.** In all 5 wrong answers, the 5 chunks it picked didn't contain the answer, and Gemini said the paper doesn't say instead of guessing. Two of the five were about values inside tables, which become scrambled text when pulled out of a PDF and are hard to match with search.
- **Speed was nearly the same.** Most of the time per question is Gemini's fixed overhead, not reading 20,000 extra tokens, so the real difference is cost.
- **So the app uses long context for one paper.** Papers fit comfortably in Gemini's context window, and accuracy matters more than tokens on the free tier. Chunked retrieval would be the better choice for paid APIs at scale or for documents too long to fit.

Caveats: 50 questions is a small test. The questions are single facts on single pages, which suits chunked retrieval better than broad questions that need several pages. And the questions and the judge are both Gemini, so the grading may favour its own style. 98 of the 100 answers came from Gemini 3.5 Flash-Lite, because 3.5 Flash was busy and the fallback took over.

## Running it yourself

You'll need Python 3.10 or newer and a free [Gemini API key](https://aistudio.google.com/).

```bash
git clone https://github.com/PiyushaKadam07/Ask-arXiv.git
cd Ask-arXiv
pip install -r requirements.txt
export GEMINI_API_KEY=your-key

python search.py "graph neural networks over-smoothing"   # compare the three searches
python answer.py "can large language models write SQL?"   # one answer in the terminal
python paper.py 2306.08656 "summarize this paper"         # ask about one paper's full text
uvicorn app:app --port 8000                               # the web app at http://localhost:8000
pytest                                                    # 41 tests, no API key needed
```

The paper sample (`data/arxiv_sample.jsonl`) and its embeddings (`data/embeddings.npy`) are in the repo, so nothing needs rebuilding. To rebuild the embeddings, run `python build_index.py`. It took almost 2 hours on a 2-core Codespace.

| Endpoint | What it does |
|---|---|
| `GET /` | The question page |
| `POST /ask` | Takes `{"question": "..."}` (3 to 300 characters), returns the answer, the 5 sources, which ones were cited, the model used, and whether it was a refusal |
| `POST /paper` | Takes `{"paper": "2306.08656 or a link", "question": "..."}`, returns the answer, the pages it cited, the number of pages read, and whether the paper was cut short |
| `GET /health` | Status and number of papers |

Each visitor can ask 10 questions a minute, to protect the free Gemini quota.

## Deployment

The app runs on Google Cloud Run. The Docker image includes the papers, the embeddings and the embedding model, so a cold start doesn't download anything. The Gemini key is stored in Secret Manager and passed to the server as an environment variable when it starts. It never appears in the code, the image or this repo.

```bash
gcloud run deploy ask-arxiv --source . --region us-east1 --allow-unauthenticated \
  --cpu 1 --memory 2Gi --min-instances 0 --max-instances 1 \
  --set-secrets GEMINI_API_KEY=gemini-api-key:latest
```

`--min-instances 0` means it costs nothing when nobody is using it. `--max-instances 1` caps the cost and keeps the rate limiter accurate, since every visitor reaches the same server.

## Project structure

```
search.py          keyword, meaning and hybrid search
build_index.py     computes the paper embeddings (run once)
answer.py          prompt, Gemini call with retries and fallback, citation checks
paper.py           download one paper's PDF, read it page by page, answer with page citations
app.py             FastAPI server: page, /ask, /health, rate limiting
static/index.html  the question page
make_questions.py  builds the test set with Gemini (structured JSON output)
evaluate.py        recall@5, MRR, citation and refusal rates
chunks.py          chunked retrieval for one paper (overlapping chunks + hybrid search)
compare_context.py long context vs chunked retrieval on 50 full-text questions
data/              20,000 papers, their embeddings, the test questions and results
tests/             41 tests with a tiny fake index, fake PDFs and a fake LLM
```

## Limitations

- Search only covers the 20,000 papers in the sample, and only their titles and abstracts. For one paper's full text, use *Ask about one paper*.
- PDF text extraction loses tables, equations and figures, so questions about a specific table or formula may get "The paper doesn't say."
- Answers depend on the free Gemini tier, which can be slow or busy at peak times.
- The rate limiter lives in the server's memory. That works with one instance, but more instances would need a shared store like Redis.
- The test questions were generated by an LLM, from the abstracts for search and from the full text for single papers, so they are easier than real questions (see above).
- Very long documents (over about 60,000 tokens) are cut off in *Ask about one paper*. Chunked retrieval, which is already built and measured, would be the way to handle them.

## Related project

The paper sample comes from my [Hybrid Indexing](https://github.com/PiyushaKadam07/Big-data-Hybrid-Indexing) project, a distributed BM25 search engine over the same 20,000 papers.

arXiv metadata is released under CC0. Code under the MIT license.

Built by **Piyusha Kadam** · [GitHub](https://github.com/PiyushaKadam07)
