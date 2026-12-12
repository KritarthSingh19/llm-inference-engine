"""HTTP API: POST /generate (streaming or not), GET /health, GET /stats.

Streaming uses server-sent events (SSE): each event is a line `data: <json>`
followed by a blank line.
    {"token_id": 9707, "text": "Hello"}          one per generated token
    {"done": true, "finish_reason": "length", "output_tokens": 32, "text": "..."}
    {"error": "..."}                              instead of "done" if it failed
If the client disconnects mid-stream, the request is cancelled and its KV blocks
are freed at once.
"""
from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from server.async_engine import AsyncEngine


class GenerateRequest(BaseModel):
    prompt: Optional[str] = Field(None, description="Text prompt (tokenized by the server)")
    prompt_token_ids: Optional[List[int]] = Field(None, description="Already-tokenized prompt")
    max_tokens: int = Field(128, ge=1, le=4096)
    stream: bool = True
    ignore_eos: bool = Field(False, description="Always generate exactly max_tokens (benchmarks)")
    chat: bool = Field(False, description="Wrap `prompt` in the model's chat template as a user turn")


class IncrementalDetokenizer:
    """Turns a growing list of token ids into text pieces, decoding only a few tokens per call.

    Decoding token by token can split one character across tokens (e.g. emoji, CJK); the partial
    result ends in U+FFFD. Such a piece is held back until the next token completes it, so the
    streamed pieces always join to the final text.

    Re-decoding the whole output for every token costs O(n) per token and O(n^2) per request, all on
    the server's event loop. Instead this keeps two offsets (the scheme used by TGI and vLLM):
    `_prefix` .. `_read` is a short window of tokens whose text was already emitted, kept so that a
    tokenizer which treats the first token of a sequence specially (e.g. SentencePiece dropping a
    leading space) sees the same context as in a full decode. Each call decodes `ids[_prefix:_read]`
    and `ids[_prefix:]` and emits the difference.
    """

    def __init__(self, tokenizer) -> None:
        self.tokenizer = tokenizer
        self.ids: List[int] = []
        self.text = ""
        self._prefix = 0     # start of the context window
        self._read = 0       # tokens before this index have been emitted

    def add(self, token_id: int) -> str:
        self.ids.append(token_id)
        decode = self.tokenizer.decode
        before = decode(self.ids[self._prefix:self._read], skip_special_tokens=True)
        after = decode(self.ids[self._prefix:], skip_special_tokens=True)
        if len(after) <= len(before) or after.endswith("\ufffd"):
            return ""        # nothing new yet (special token, or an incomplete character)
        piece = after[len(before):]
        self._prefix, self._read = self._read, len(self.ids)
        self.text += piece
        return piece


def _sse(obj: Dict[str, Any]) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


def create_app(async_engine: AsyncEngine, tokenizer, model_info: Optional[dict] = None) -> FastAPI:
    """Build the FastAPI app. The engine thread starts and stops with the app."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async_engine.start()
        yield
        async_engine.stop()

    app = FastAPI(title="llm-inference-engine", lifespan=lifespan)
    info = dict(model_info or {})

    def prompt_ids(req: GenerateRequest) -> List[int]:
        if (req.prompt is None) == (req.prompt_token_ids is None):
            raise HTTPException(400, "give exactly one of `prompt` or `prompt_token_ids`")
        if req.prompt_token_ids is not None:
            if req.chat:
                raise HTTPException(400, "`chat` needs a text `prompt`")
            ids = req.prompt_token_ids
        elif req.chat:
            # render to text, then tokenize: tokenize=True returns a dict in some transformers versions
            text = tokenizer.apply_chat_template([{"role": "user", "content": req.prompt}],
                                                 add_generation_prompt=True, tokenize=False)
            ids = tokenizer.encode(text, add_special_tokens=False)
        else:
            ids = tokenizer.encode(req.prompt, add_special_tokens=False)
        if not ids:
            raise HTTPException(400, "prompt is empty")
        vocab = info.get("vocab_size")
        if vocab is not None and any(not 0 <= t < vocab for t in ids):
            raise HTTPException(400, f"token ids must be in [0, {vocab})")
        return ids

    @app.post("/generate")
    async def generate(req: GenerateRequest):
        ids = prompt_ids(req)
        eos = None if req.ignore_eos else tokenizer.eos_token_id
        handle = async_engine.submit(ids, req.max_tokens, eos)
        detok = IncrementalDetokenizer(tokenizer)

        if req.stream:
            async def body() -> AsyncIterator[str]:
                finished = False
                try:
                    while True:
                        kind, value = await handle.events.get()
                        if kind == "token":
                            yield _sse({"token_id": value, "text": detok.add(value)})
                            continue
                        finished = True
                        if kind == "done":
                            yield _sse({"done": True, "finish_reason": value,
                                        "output_tokens": len(detok.ids), "text": detok.text})
                        else:
                            yield _sse({"error": value})
                        return
                finally:
                    # Runs when the client disconnects (Starlette cancels or closes this
                    # generator): free the request's KV blocks straight away.
                    if not finished:
                        async_engine.abort(handle)
            return StreamingResponse(body(), media_type="text/event-stream",
                                     headers={"Cache-Control": "no-cache"})

        token_ids: List[int] = []
        finished = False
        try:
            while True:
                kind, value = await handle.events.get()
                if kind == "token":
                    token_ids.append(value)
                    detok.add(value)
                    continue
                finished = True
                if kind == "error":
                    raise HTTPException(422, value)
                return {"text": detok.text, "token_ids": token_ids, "finish_reason": value,
                        "usage": {"prompt_tokens": len(ids), "output_tokens": len(token_ids)}}
        finally:
            if not finished:
                async_engine.abort(handle)

    @app.get("/health")
    async def health():
        alive = async_engine.stats()["engine_alive"]
        if not alive:
            raise HTTPException(503, f"engine thread not running: {async_engine.failure!r}")
        return {"status": "ok"}

    @app.get("/stats")
    async def stats():
        return {**async_engine.stats(), **info}

    return app
