"""Inference API for the frozen HW3 RAG configuration."""

import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

log = logging.getLogger("uvicorn.error")


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=4000)

    @field_validator("question")
    @classmethod
    def nonblank(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("question must not be blank")
        return value


class SearchRequest(Question):
    top_k: int = Field(default=5, ge=1, le=20)


class HealthResponse(BaseModel):
    status: str


class Components(BaseModel):
    retriever: bool
    llm: bool


class ReadyResponse(BaseModel):
    ready: bool
    components: Components


class Fragment(BaseModel):
    chunk_id: str
    doc_id: str
    page_number: int
    text: str


class SearchResponse(BaseModel):
    results: list[Fragment]


class Citation(BaseModel):
    source_id: str
    doc_id: str
    page_number: int


class AnswerResponse(BaseModel):
    status: str
    answer: str
    citations: list[Citation]
    validation_error: str | None


class AnswerRequest(Question):
    pass


class Pipeline:
    def __init__(self):
        self.retriever = None
        self.llm = None
        self.search_lock = threading.Lock()
        self.llm_lock = threading.Lock()

    def initialize(self):
        import torch

        import rag_experiment as rag

        device = os.getenv("FINREPORT_DEVICE", "cpu")
        if device not in ("cpu", "cuda") or (
            device == "cuda" and not torch.cuda.is_available()
        ):
            raise RuntimeError("Requested device unavailable")
        if os.getenv("FINREPORT_DATA_DIR"):
            rag.DATA = Path(os.environ["FINREPORT_DATA_DIR"])
        try:
            chunks, digest = rag.load_corpus()
            self.retriever = rag.Retriever(
                chunks,
                digest,
                "bge_m3",
                device=device,
                cache_dir=os.getenv("FINREPORT_INDEX_DIR"),
            )
        except Exception:
            log.exception("Retriever initialization failed")
        try:
            from llama_cpp import Llama, llama_supports_gpu_offload

            if device == "cuda" and not llama_supports_gpu_offload():
                raise RuntimeError("llama.cpp GPU offload unavailable")
            path = rag.model_files(
                Path(os.getenv("FINREPORT_LLM_DIR", ".venv/models/qwen"))
            )
            self.llm = Llama(
                model_path=str(path),
                n_ctx=4096,
                seed=42,
                n_gpu_layers=-1 if device == "cuda" else 0,
                chat_format="chatml",
                verbose=False,
            )
        except Exception:
            log.exception("LLM initialization failed")

    def search(self, question, top_k):
        if self.retriever is None:
            raise HTTPException(503, "Retriever unavailable")
        with self.search_lock:
            return self.retriever.search(question, top_k)

    def answer(self, question):
        import rag_experiment as rag

        if self.llm is None:
            raise HTTPException(503, "LLM unavailable")
        contexts = self.search(question, 5)
        if not contexts:
            return rag.validate_response(
                '{"status":"refuse","answer":"","citations":[]}', []
            )
        with self.llm_lock:
            prompt = rag.prompt_for(question, contexts)
            while (
                len(contexts) > 1
                and len(self.llm.tokenize((rag.SYSTEM + prompt).encode())) > 3400
            ):
                contexts.pop()
                prompt = rag.prompt_for(question, contexts)
            if len(self.llm.tokenize((rag.SYSTEM + prompt).encode())) > 3400:
                raise HTTPException(422, "Input exceeds token budget")
            response = self.llm.create_chat_completion(
                messages=[
                    {"role": "system", "content": rag.SYSTEM},
                    {"role": "user", "content": prompt},
                ],
                temperature=0,
                max_tokens=384,
                response_format={"type": "json_object"},
            )
        return rag.validate_response(
            response["choices"][0]["message"]["content"] or "", contexts
        )


def create_app(factory=Pipeline):
    @asynccontextmanager
    async def lifespan(app):
        app.state.pipeline = factory()
        try:
            app.state.pipeline.initialize()
        except Exception:
            log.exception("Pipeline initialization failed")
        yield

    app = FastAPI(title="FinReport AI", lifespan=lifespan)

    @app.middleware("http")
    async def timing(request, call_next):
        start = time.perf_counter()
        try:
            return await call_next(request)
        finally:
            log.info(
                "%s %s %.3f ms",
                request.method,
                request.url.path,
                (time.perf_counter() - start) * 1000,
            )

    @app.exception_handler(Exception)
    async def errors(request, exc):
        log.exception("Request failed", exc_info=exc)
        return JSONResponse(
            status_code=500, content={"detail": "Internal service error"}
        )

    @app.get("/health", response_model=HealthResponse)
    def health():
        return {"status": "ok"}

    @app.get(
        "/ready",
        response_model=ReadyResponse,
        responses={503: {"model": ReadyResponse}},
    )
    def ready(request: Request):
        p = request.app.state.pipeline
        components = {"retriever": p.retriever is not None, "llm": p.llm is not None}
        return JSONResponse(
            status_code=200 if all(components.values()) else 503,
            content={"ready": all(components.values()), "components": components},
        )

    @app.post("/search", response_model=SearchResponse)
    def search(body: SearchRequest, request: Request):
        return {"results": request.app.state.pipeline.search(body.question, body.top_k)}

    @app.post("/answer", response_model=AnswerResponse)
    def answer(body: AnswerRequest, request: Request):
        return request.app.state.pipeline.answer(body.question)

    return app


app = create_app()
