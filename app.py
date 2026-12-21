"""ShopEase AI Chatbot web server built with Starlette and Uvicorn."""

from __future__ import annotations

from pathlib import Path
import uuid

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
import uvicorn

from ai_engine import (
    MODEL_NAME,
    generate_chat_reply,
    get_configured_api_key,
    reset_session,
)
from store_tools import get_catalog_summary, reset_working_state

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"


async def homepage(request: Request) -> FileResponse:
    """Serve the main ShopEase AI web chat interface."""
    return FileResponse(STATIC_DIR / "index.html")


async def health(request: Request) -> JSONResponse:
    """Return server status, AI mode, and catalog summary."""
    has_env_key = bool(get_configured_api_key())
    return JSONResponse(
        {
            "ok": True,
            "mode": "gemini" if has_env_key else "demo",
            "model": MODEL_NAME,
            "has_env_key": has_env_key,
            "catalog": get_catalog_summary(),
        }
    )


async def catalog(request: Request) -> JSONResponse:
    """Return current mock orders and category overview for the sidebar."""
    return JSONResponse(get_catalog_summary())


async def chat(request: Request) -> JSONResponse:
    """Handle a chat turn from the browser UI."""
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    message = str(payload.get("message", "")).strip()
    if not message:
        return JSONResponse({"error": "Message cannot be empty."}, status_code=400)

    session_id = str(payload.get("session_id") or uuid.uuid4())
    api_key = payload.get("api_key")

    result = generate_chat_reply(
        session_id=session_id,
        user_message=message,
        api_key_override=api_key,
    )
    result["session_id"] = session_id
    return JSONResponse(result)


async def reset(request: Request) -> JSONResponse:
    """Reset conversation state (and optionally restore sample order statuses)."""
    try:
        payload = await request.json()
    except Exception:
        payload = {}

    session_id = str(payload.get("session_id", ""))
    if session_id:
        reset_session(session_id)
    if payload.get("reset_orders"):
        reset_working_state()

    return JSONResponse({"ok": True, "catalog": get_catalog_summary()})


routes = [
    Route("/", endpoint=homepage, methods=["GET"]),
    Route("/api/health", endpoint=health, methods=["GET"]),
    Route("/api/catalog", endpoint=catalog, methods=["GET"]),
    Route("/api/chat", endpoint=chat, methods=["POST"]),
    Route("/api/reset", endpoint=reset, methods=["POST"]),
    Mount("/static", app=StaticFiles(directory=str(STATIC_DIR)), name="static"),
]

app = Starlette(debug=False, routes=routes)


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
