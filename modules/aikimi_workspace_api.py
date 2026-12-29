"""Workspace routes shared by the regular WebUI and API-only server."""

import hashlib
import mimetypes
import os
import re
from contextlib import ExitStack, contextmanager
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from modules.aikimi_security.auth import workspace_auth
from modules_forge.aikimi_gallery import Gallery
from modules_forge.prompt_library import PromptLibrary, expand_wildcards
from modules_forge.workspace_store import open_regular


class MediaAction(BaseModel):
    id: str = Field(max_length=2048)
    enabled: bool = False


class Expansion(BaseModel):
    text: str = Field(max_length=16384)
    seed: int | None = None


@contextmanager
def _checked():
    try:
        yield
    except (OSError, ValueError, RecursionError):
        raise HTTPException(400, "入力またはローカルファイルを確認してください。") from None


MAX_REQUEST_BYTES = 64 * 1024


def _media_range(request: Request, etag: str, size: int) -> tuple[int, int] | None:
    """Return [start, stop), an empty interval for 416, or None to ignore Range."""
    ranges = request.headers.getlist("range")
    if len(ranges) != 1 or request.headers.getlist("if-range") not in ([], [etag]):
        return None
    match = re.fullmatch(r"bytes=(?:([0-9]+)-([0-9]*)|-([0-9]+))", ranges[0].strip(" \t"), re.IGNORECASE | re.ASCII)
    if not match:
        return None

    # Compare normalized decimals before clipping. Range numerals can exceed int()'s digit limit.
    def offset(digits):
        return int(digits) if len(digits) <= len(str(size)) else size

    first, last, suffix = match.groups()
    if suffix:
        length = suffix.lstrip("0") or "0"
        if not size and length != "0":
            return None  # No last byte to describe in Content-Range.
        return max(0, size - offset(length)), size
    first = first.lstrip("0") or "0"
    if not last:
        return offset(first), size
    last = last.lstrip("0") or "0"
    if (len(first), first) > (len(last), last):
        return None
    return offset(first), min(size, offset(last) + 1)


def _media_chunks(stream, remaining):
    while remaining:
        chunk = stream.read(min(remaining, 65536))
        if not chunk:
            break
        remaining -= len(chunk)
        yield chunk


class _MediaResponse(StreamingResponse):
    def __init__(self, stream, length, **kwargs):
        self.stream = stream
        super().__init__(_media_chunks(stream, length), background=BackgroundTask(stream.close), **kwargs)

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        except BaseException:
            # Starlette skips the background task if reading or sending fails.
            self.stream.close()
            raise


async def bounded_json_request(request: Request):
    if request.headers.get("content-type", "").partition(";")[0].strip().lower() != "application/json":
        raise HTTPException(415, "Use application/json")
    length = request.headers.get("content-length")
    if length is not None:
        try:
            size = int(length)
            if size < 0:
                raise ValueError
        except ValueError:
            raise HTTPException(400, "Invalid Content-Length") from None
        if size > MAX_REQUEST_BYTES:
            raise HTTPException(413, "Request body too large")

    received = 0

    async def receive():
        nonlocal received
        message = await request.receive()
        received += len(message.get("body", b""))
        if received > MAX_REQUEST_BYTES:
            raise HTTPException(413, "Request body too large")
        return message

    limited = Request(request.scope, receive)
    await limited.body()
    return limited


def register_workspace_routes(app):
    from modules import aikimi_diagnostics
    from modules.paths_internal import data_path
    from modules.shared_cmd_options import cmd_opts
    from modules_forge.gpu_residency import release_idle
    from modules_forge.model_summary import model_summary

    authorize = workspace_auth(cmd_opts)

    class WorkspaceRoute(APIRoute):
        def get_route_handler(self):
            handle = super().get_route_handler()

            async def secured(request: Request):
                await authorize(request)
                if request.method in {"POST", "DELETE"}:
                    request = await bounded_json_request(request)
                return await handle(request)

            return secured

    gallery = Gallery(Path(data_path).resolve())
    library = PromptLibrary(gallery.root)

    def browse(
        studio: str = "",
        media: str = "",
        query: str = "",
        favorites: bool = False,
        order: str = "newest",
        offset: int = 0,
        limit: int = 40,
    ):
        with _checked():
            return gallery.list_items(studio, media, query, favorites, order, offset, limit)

    def preview(id: str, request: Request):
        with _checked(), ExitStack() as cleanup:
            path = gallery.media_path(id)
            stream = open_regular(path)
            cleanup.callback(stream.close)
            info = os.fstat(stream.fileno())
            size = info.st_size
            identity = f"{info.st_mtime_ns}:{info.st_ctime_ns}:{size}:{info.st_ino}".encode()
            etag = f'"{hashlib.sha256(identity).hexdigest()}"'
            headers = {
                "Accept-Ranges": "bytes",
                "ETag": etag,
                "Cache-Control": "private, max-age=60, must-revalidate",
                "Vary": "Cookie, Authorization",
                "X-Content-Type-Options": "nosniff",
                "Content-Security-Policy": "sandbox",
            }
            for value in request.headers.getlist("if-none-match"):
                if value.strip() == "*" or any(tag.strip().removeprefix("W/") == etag for tag in value.split(",")):
                    return Response(status_code=304, headers=headers)

            selected = _media_range(request, etag, size)
            start, stop = selected or (0, size)
            if selected is not None:
                if start >= stop:
                    headers["Content-Range"] = f"bytes */{size}"
                    return Response(status_code=416, headers=headers)
                stream.seek(start)
                headers["Content-Range"] = f"bytes {start}-{stop - 1}/{size}"
            length = stop - start
            headers["Content-Length"] = str(length)
            response = _MediaResponse(
                stream,
                length,
                status_code=206 if selected is not None else 200,
                media_type=mimetypes.guess_type(path.name)[0],
                headers=headers,
            )
            cleanup.pop_all()  # The streaming response now owns the open file.
            return response

    def thumbnail(id: str, request: Request):
        with _checked():
            info, render = gallery.prepare_thumbnail(id)
            identity = f"{info.st_mtime_ns}:{info.st_size}:{info.st_ino}".encode()
            etag = f'"{hashlib.sha256(identity).hexdigest()}"'
            headers = {
                "ETag": etag,
                "Cache-Control": "private, max-age=60, must-revalidate",
                "Vary": "Cookie, Authorization",
                "X-Content-Type-Options": "nosniff",
            }
            for value in request.headers.getlist("if-none-match"):
                if value.strip() == "*" or any(tag.strip().removeprefix("W/") == etag for tag in value.split(",")):
                    return Response(status_code=304, headers=headers)
            return Response(render(), media_type="image/webp", headers=headers)

    def favorite(action: MediaAction):
        with _checked():
            gallery.favorite(action.id, action.enabled)
            return {"favorite": action.enabled}

    def quarantine(action: MediaAction):
        with _checked():
            gallery.quarantine(action.id)
            return {"quarantined": True}

    def entries():
        with _checked():
            return library.entries()

    def save(entry: dict):
        with _checked():
            return library.save(entry)

    def delete(entry_id: str):
        with _checked():
            library.delete(entry_id)
            return {"deleted": True}

    def expand(body: Expansion):
        with _checked():
            prompt, seed = expand_wildcards(body.text, body.seed)
            return {"prompt": prompt, "seed": seed}

    def release():
        with _checked():
            return {"message": release_idle()}

    def model_summary_api():
        return model_summary()

    router = APIRouter(route_class=WorkspaceRoute)
    aikimi_diagnostics.register_api_routes(router)
    for suffix, method, handler in (
        ("gallery", "GET", browse),
        ("gallery/media", "GET", preview),
        ("gallery/thumbnail", "GET", thumbnail),
        ("gallery/favorite", "POST", favorite),
        ("gallery/quarantine", "POST", quarantine),
        ("prompt-library", "GET", entries),
        ("prompt-library", "POST", save),
        ("prompt-library/{entry_id}", "DELETE", delete),
        ("prompt-library/expand", "POST", expand),
        ("models/summary", "GET", model_summary_api),
        ("gpu/release", "POST", release),
    ):
        router.add_api_route("/aikimi/api/v1/" + suffix, handler, methods=[method])
    app.include_router(router)
