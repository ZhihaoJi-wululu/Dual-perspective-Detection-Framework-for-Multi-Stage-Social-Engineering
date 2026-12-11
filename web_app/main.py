"""
Web application entrypoint for new_sed_agent.

Supports desktop mode via PyWebView and browser development mode.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

import uvicorn
from fastapi import FastAPI, WebSocket
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles


project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from web_app.api.routes import router as api_router
from web_app.api.websocket import handle_simulation_websocket


app = FastAPI(
    title="Social Engineering Attack Simulation Sandbox",
    description="new_sed_agent Web adapter with real-time simulation and ablation experiments.",
    version="2.0.0",
)

static_dir = Path(__file__).resolve().parent / "static"
texture_dir = project_root / "texture"

app.include_router(api_router)
app.mount("/texture", StaticFiles(directory=str(texture_dir)), name="texture")


@app.get("/")
async def root():
    index = static_dir / "index.html"
    return FileResponse(index) if index.is_file() else RedirectResponse(app.docs_url)


@app.get("/attack-chain-demo")
@app.get("/attack-chain-demo/")
async def attack_chain_demo():
    return await root()


if static_dir.is_dir():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.websocket("/ws/simulation/{client_id}")
    async def websocket_endpoint(websocket: WebSocket, client_id: str):
        await handle_simulation_websocket(websocket, client_id)


def run_server(host: str = "127.0.0.1", port: int = 8000):
    uvicorn.run(app, host=host, port=port, log_level="info")


def run_desktop_app():
    try:
        import webview
    except ImportError:
        print("PyWebView is not installed; falling back to browser mode. Please run: pip install pywebview")
        run_server()
        return

    server_thread = threading.Thread(
        target=run_server,
        kwargs={"host": "127.0.0.1", "port": 8000},
        daemon=True,
    )
    server_thread.start()
    time.sleep(1)

    webview.create_window(
        title="Social Engineering Attack Simulation Sandbox",
        url="http://127.0.0.1:8000",
        width=1500,
        height=920,
        resizable=True,
        min_size=(1120, 760),
    )
    webview.start()


def main():
    parser = argparse.ArgumentParser(description="Social Engineering Attack Simulation Sandbox")
    parser.add_argument("--dev", action="store_true", help="Start the web service only")
    parser.add_argument("--host", default="127.0.0.1", help="Service bind address")
    parser.add_argument("--port", type=int, default=8000, help="Service port")
    args = parser.parse_args()

    if args.dev:
        print(f"Development mode started: http://{args.host}:{args.port}")
        run_server(args.host, args.port)
        return

    run_desktop_app()


if __name__ == "__main__":
    main()
