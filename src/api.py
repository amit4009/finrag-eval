"""
src/api.py -- the RAG pipeline as a web service (Phase 4).

    POST /ask     {"question": "..."} -> answer, the retrieved pages (text, and
                  whether the answer cites them), timings, cost
    GET  /health  what is being served: generator model, prompt hash, commit

    uv run uvicorn src.api:app --port 8000

It serves exactly the pipeline the eval suite measures (RagPipeline, built once
at startup), so the eval numbers describe what the API returns.

TRACING: eval runs keep LangSmith off (.env LANGSMITH_TRACING=false: suite
runs used up the monthly trace limit). The live service is where traces are
useful, so each /ask call is traced on its own, into its own project
(FINRAG_API_TRACE_PROJECT, default "finrag-eval-api"). FINRAG_API_TRACING=false
turns it off; without LANGSMITH_API_KEY nothing is sent.

REQUEST LOG: every /ask call, answered or failed, appends one JSON line to
FINRAG_REQUEST_LOG (default logs/requests.jsonl, gitignored): the question,
answer, retrieved pages with their text (the online evals judge faithfulness
against them), timings, cost and what was served. request_id ties a line to
its LangSmith trace. Questions are stored as asked, locally only. A failed
write is reported on stderr and never fails the request.

ONE REQUEST AT A TIME: cost accounting (src/usage) and the reranker's cache are
process-wide, so /ask calls run under a lock. Fine for a single-user demo; a
multi-user deployment would need per-request accounting first.
"""

import json
import os
import re
import subprocess
import sys
import threading
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException
from langsmith import tracing_context
from pydantic import BaseModel, Field

from src import config, usage
from src.generator import is_abstention, prompt

TRACING = os.getenv("FINRAG_API_TRACING", "true").lower() == "true" and bool(os.getenv("LANGSMITH_API_KEY"))
TRACE_PROJECT = os.getenv("FINRAG_API_TRACE_PROJECT", "finrag-eval-api")
MAX_QUESTION_CHARS = 1000
LOG_PATH = Path(os.getenv("FINRAG_REQUEST_LOG", "logs/requests.jsonl"))
RERANK_CACHE_MAX = 1000     # a long-running service would otherwise grow the cache without bound

STATE = {}                  # the pipeline, built at startup
LOCK = threading.Lock()


def _git_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def _prompt_hash():
    import hashlib
    return hashlib.sha256(str(prompt).encode()).hexdigest()[:12]   # same hash as run_suite


SERVED = {"generator_model": config.GENERATOR_MODEL, "rerank_model": config.RERANK_MODEL,
          "prompt_hash": _prompt_hash(), "git_sha": _git_sha()}


def build_pipeline():
    from src.rag_pipeline import RagPipeline
    return RagPipeline()


@asynccontextmanager
async def lifespan(app):
    STATE["rag"] = build_pipeline()
    yield
    STATE.clear()


app = FastAPI(title="finrag-eval", description="Answers questions about SEC filings, with citations.",
              lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=MAX_QUESTION_CHARS)


class Source(BaseModel):
    doc_name: str
    page: int                 # 0-based, as cited: [doc_name p.N]
    cited: bool               # does the answer cite this page?
    text: str                 # the page as the generator saw it
    pdf_url: str              # the filing on FinanceBench's GitHub (open at PDF page N + 1)


class AskResponse(BaseModel):
    request_id: str           # the request's line in the log, and its LangSmith trace's metadata
    answer: str
    declined: bool            # the fixed abstain sentence: the filings retrieved don't answer it
    sources: list[Source]     # the retrieved pages, in rank order
    timings_ms: dict[str, float]
    cost_usd: float
    generator_model: str
    prompt_hash: str


PDF_BASE = "https://github.com/patronus-ai/financebench/blob/main/pdfs"
CITATION = re.compile(r"\[([A-Za-z0-9_&.\-]+) p\.(\d+)\]")


def cited_pages(answer):
    """{(doc_name, page)} the answer cites as [doc_name p.N]."""
    return {(doc, int(page)) for doc, page in CITATION.findall(answer)}


def sources(result):
    cited = cited_pages(result["answer"])
    out = []
    for src, chunk in zip(result["sources"], result["context"]):
        doc, page = src["doc_name"], int(src["page"])
        out.append({"doc_name": doc, "page": page, "cited": (doc, page) in cited,
                    "text": chunk.split("\n", 1)[1] if "\n" in chunk else chunk,   # drop the [label] line
                    "pdf_url": f"{PDF_BASE}/{doc}.pdf"})
    return out


def log_request(entry):
    """Append one line to the request log; a failed write never fails the request."""
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError as e:
        print(f"request log write failed ({e})", file=sys.stderr)


def _total_usd():
    return sum(t["usd"] for t in usage.TOTALS.values())


@app.get("/health")
def health():
    return {"status": "ok" if "rag" in STATE else "starting", "tracing": TRACING, **SERVED}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    rag = STATE.get("rag")
    if rag is None:
        raise HTTPException(503, "the pipeline is still loading")
    question = req.question.strip()
    request_id = uuid.uuid4().hex
    entry = {"request_id": request_id, "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "question": question, **SERVED}
    with LOCK:
        cache = getattr(rag.retriever, "cache", None)
        if cache is not None and len(cache) > RERANK_CACHE_MAX:
            cache.clear()
        before = _total_usd()
        try:
            with tracing_context(enabled=TRACING, project_name=TRACE_PROJECT,
                                 metadata={**SERVED, "request_id": request_id}, tags=["api"]):
                result = rag.invoke(question)
        except Exception as e:   # noqa: BLE001 -- an upstream failure is the service's 503, not a crash
            log_request({**entry, "status": "error", "error": type(e).__name__,
                         "cost_usd": round(_total_usd() - before, 6)})
            raise HTTPException(503, f"answering failed ({type(e).__name__}); try again") from e
        cost = _total_usd() - before
    response = AskResponse(
        request_id=request_id,
        answer=result["answer"],
        declined=is_abstention(result["answer"]),
        sources=sources(result),
        timings_ms={k: round(v, 1) for k, v in result["timings_ms"].items()},
        cost_usd=round(cost, 6),
        generator_model=SERVED["generator_model"],
        prompt_hash=SERVED["prompt_hash"],
    )
    log_request({**entry, "status": "ok",
                 **response.model_dump(exclude={"request_id", "generator_model", "prompt_hash"})})
    return response
