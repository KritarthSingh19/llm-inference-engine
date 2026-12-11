"""Run the engine in one background thread; talk to it from asyncio.

LLMEngine is not thread-safe, and each step() blocks while the GPU works. So:
  * ONE background thread owns the engine and is the only code that touches it;
  * HTTP handlers (asyncio, event-loop thread) send it commands through a
    thread-safe queue: "add this request", "cancel that one";
  * after every step the thread hands each request its new tokens through that
    request's own asyncio.Queue (via loop.call_soon_threadsafe).

Events delivered to a request's queue, in order:
    ("token", token_id)            one per generated token
    ("done", finish_reason)        "stop" (EOS), "length" (max tokens), "cancelled"
    ("error", message)             e.g. prompt can never fit; or the engine thread failed
After "done" or "error" nothing more is sent.
"""
from __future__ import annotations

import asyncio
import queue
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from engine.scheduler import Sequence, SequenceStatus


@dataclass
class RequestHandle:
    prompt_ids: List[int]
    max_new_tokens: int
    eos_token_id: Optional[int]
    loop: asyncio.AbstractEventLoop
    events: asyncio.Queue = field(default_factory=asyncio.Queue)
    seq: Optional[Sequence] = None   # set by the engine thread once added
    emitted: int = 0                 # tokens already sent to `events`
    closed: bool = False             # "done"/"error" sent (engine-thread view)

    def _send(self, kind: str, value) -> None:
        self.loop.call_soon_threadsafe(self.events.put_nowait, (kind, value))


class AsyncEngine:
    def __init__(self, engine, idle_wait_s: float = 0.05) -> None:
        self.engine = engine
        self.idle_wait_s = idle_wait_s
        self._inbox: "queue.Queue[tuple]" = queue.Queue()
        self._active: Dict[int, RequestHandle] = {}
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.failure: Optional[BaseException] = None   # set if the engine thread dies

    # ------------------------------------------------------- event-loop side
    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("AsyncEngine already started")
        self._thread = threading.Thread(target=self._run, name="engine-loop", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        self._stop.set()
        self._inbox.put(("wake", None))
        if self._thread is not None:
            self._thread.join(timeout)

    def submit(self, prompt_ids: List[int], max_new_tokens: int,
               eos_token_id: Optional[int] = None) -> RequestHandle:
        """Queue a request. Call from a coroutine; read tokens from handle.events."""
        if self.failure is not None:
            raise RuntimeError(f"engine thread has failed: {self.failure!r}")
        handle = RequestHandle(list(prompt_ids), max_new_tokens, eos_token_id,
                               loop=asyncio.get_running_loop())
        self._inbox.put(("add", handle))
        return handle

    def abort(self, handle: RequestHandle) -> None:
        """Cancel a request (e.g. the client disconnected). Safe to call at any time."""
        self._inbox.put(("abort", handle))

    def stats(self) -> dict:
        """Approximate counters for monitoring (read without locking)."""
        e, s = self.engine, self.engine.scheduler
        alloc = e.pool.allocator
        return {
            "running": len(s.running), "waiting": len(s.waiting), "active_requests": len(self._active),
            "free_blocks": alloc.num_free_blocks, "total_blocks": alloc.num_blocks,
            "steps": e.num_steps, "preemptions": e.num_preemptions,
            # healthy = thread running AND no failure recorded (clients are told about a
            # failure just before the thread exits, so is_alive() alone lags behind)
            "engine_alive": self._thread is not None and self._thread.is_alive() and self.failure is None,
        }

    # ------------------------------------------------------ engine-thread side
    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                self._drain_inbox(block=not self.engine.has_unfinished())
                if self.engine.has_unfinished():
                    self.engine.step()
                    self._publish()
        except BaseException as exc:  # propagate to every waiting client, then stop
            self.failure = exc
            for h in list(self._active.values()):
                h._send("error", f"engine failure: {exc!r}")
                h.closed = True
            self._active.clear()
            raise

    def _drain_inbox(self, block: bool) -> None:
        try:
            cmd = self._inbox.get(timeout=self.idle_wait_s) if block else self._inbox.get_nowait()
        except queue.Empty:
            return
        while True:
            self._handle(*cmd)
            try:
                cmd = self._inbox.get_nowait()
            except queue.Empty:
                return

    def _handle(self, kind: str, handle: Optional[RequestHandle]) -> None:
        if kind == "add":
            handle.seq = self.engine.add_request(handle.prompt_ids, handle.max_new_tokens,
                                                 handle.eos_token_id)
            self._active[handle.seq.seq_id] = handle
        elif kind == "abort":
            if handle.closed or handle.seq is None:
                return
            self.engine.abort(handle.seq)
            self._active.pop(handle.seq.seq_id, None)
            if handle.seq.status is SequenceStatus.ABORTED:
                handle._send("done", "cancelled")
            handle.closed = True

    def _publish(self) -> None:
        """Send new tokens to each request; close the finished ones."""
        for sid, h in list(self._active.items()):
            seq = h.seq
            new = seq.output_token_ids[h.emitted:]
            for tok in new:
                h._send("token", tok)
            h.emitted += len(new)
            if seq.status is SequenceStatus.FINISHED:
                hit_eos = seq.eos_token_id is not None and seq.output_token_ids[-1:] == [seq.eos_token_id]
                h._send("done", "stop" if hit_eos else "length")
            elif seq.status is SequenceStatus.ABORTED:  # scheduler rejected it: can never fit
                h._send("error", "request can never fit in the KV cache or the per-step token budget")
            else:
                continue
            h.closed = True
            del self._active[sid]
