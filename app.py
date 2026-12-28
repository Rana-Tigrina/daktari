"""Web entry point: the page, and a small JSON API behind it. Vercel runs `app` as is.

Notes are processed in memory and never written to disk or to the logs.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from daktari import files
from daktari.guard import Guard
from daktari.service import MAX_NOTE, MIN_NOTE, Service

app = FastAPI(title="Daktari", docs_url=None, redoc_url=None, openapi_url=None)
service = Service()
guard = Guard()

HEADERS = {
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
                               "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


class Reject(Exception):
    def __init__(self, status: int, message: str):
        self.status, self.message = status, message


@app.exception_handler(Reject)
async def _reject(_: Request, e: Reject):
    return JSONResponse({"error": e.message}, e.status)


@app.middleware("http")
async def _headers(request: Request, call_next):
    res = await call_next(request)
    res.headers.update(HEADERS)
    if request.url.path.startswith("/api/"):
        res.headers["Cache-Control"] = "no-store"
    return res


def visitor(request: Request) -> str:
    # On Vercel this header is set by the platform and a client cannot forge it. Elsewhere it
    # could be forged, so it is only trusted there.
    ip = request.headers.get("x-real-ip") if os.environ.get("VERCEL") else None
    return guard.visitor(ip or (request.client.host if request.client else "unknown"))


async def admit(request: Request, limit: int) -> tuple[str, bytes]:
    """Rate limit, refuse other sites' pages, and read at most `limit` bytes."""
    if request.headers.get("sec-fetch-site", "same-origin") not in ("same-origin", "none"):
        raise Reject(403, "Requests from other sites are not allowed.")
    who = visitor(request)
    if not await run_in_threadpool(guard.request_ok, who):
        raise Reject(429, "Too many requests. Wait a minute and try again.")
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > limit:
            raise Reject(413, "That is too large. Send one visit note at a time.")
    return who, bytes(body)


@app.get("/api/status")
def status():
    return {"ai": service.ai.available, "max_chars": MAX_NOTE}


@app.post("/api/extract")
async def extract(request: Request):
    _, body = await admit(request, files.MAX_FILE)
    try:
        text = await run_in_threadpool(files.extract, body)
        return {"text": text[:MAX_NOTE], "cut": len(text) > MAX_NOTE}
    except files.BadFile as e:
        raise Reject(422, str(e)) from e


def whole(text: str) -> str:
    """JSON can carry half of an emoji, which cannot be written out again."""
    return text.encode("utf-8", "replace").decode()


async def read_note(request: Request) -> tuple[str, str, dict]:
    who, body = await admit(request, MAX_NOTE * 8)
    try:
        data = json.loads(body)
        text = data["text"]
    except (ValueError, KeyError, TypeError, RecursionError) as e:
        raise Reject(400, "Send JSON with a text field.") from e
    if not isinstance(text, str) or len(text.strip()) < MIN_NOTE:
        raise Reject(422, "That note is too short to code. Add the diagnosis or main complaint.")
    if len(text) > MAX_NOTE:
        raise Reject(413, f"Notes can be up to {MAX_NOTE:,} characters. Send one visit at a time.")
    return who, whole(text), data


@app.post("/api/preview")
async def preview(request: Request):
    """What the AI company would receive for this note. Nothing is sent to it here."""
    _, text, _ = await read_note(request)
    return await run_in_threadpool(service.for_ai, text)


@app.post("/api/code")
async def code(request: Request):
    who, text, data = await read_note(request)
    return await run_in_threadpool(service.code, text, data.get("ai", False) is True, who, guard)


@app.post("/api/search")
async def search(request: Request):
    """Find another code by its number or by words. POST, so that the words stay out of server logs."""
    _, body = await admit(request, 2000)
    try:
        q = json.loads(body)["q"]
    except (ValueError, KeyError, TypeError, RecursionError) as e:
        raise Reject(400, "Send JSON with a q field.") from e
    if not isinstance(q, str):
        raise Reject(400, "Send JSON with a q field.")
    if not 2 <= len(q.strip()) <= 100:
        raise Reject(422, "Type a code or a condition, up to 100 characters.")
    return {"codes": await run_in_threadpool(service.find, whole(q))}


app.mount("/", StaticFiles(directory=Path(__file__).parent / "web", html=True))
