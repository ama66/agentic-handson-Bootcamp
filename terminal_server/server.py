"""Course terminal helper.

Serves the course pages at http://127.0.0.1:8765 and gives each chapter page a real
terminal (PowerShell on Windows), already open in that chapter's folder.

Start it with "Start Terminal.bat" in the course folder (or: uv run server.py).
It only listens on your own computer (127.0.0.1) and only accepts terminal
connections from its own pages.
"""
import asyncio
import json
import os
import sys
import threading
import webbrowser
from pathlib import Path

from aiohttp import web

ROOT = Path(__file__).resolve().parent.parent          # the course folder
HOST, PORT = "127.0.0.1", 8765
ORIGIN = f"http://{HOST}:{PORT}"

if sys.platform == "win32":
    from winpty import PtyProcess
    SHELL = "powershell.exe -NoLogo"
else:
    from ptyprocess import PtyProcessUnicode as PtyProcess
    SHELL = [os.environ.get("SHELL", "/bin/bash")]


def chapter_dir(name: str) -> Path:
    """The chapter folder to open the terminal in. Anything outside the course falls back to the course folder."""
    p = (ROOT / name).resolve()
    if p.is_dir() and (p == ROOT or ROOT in p.parents):
        return p
    return ROOT


async def terminal(request: web.Request) -> web.StreamResponse:
    if request.headers.get("Origin") != ORIGIN:          # only our own pages may open a terminal
        return web.Response(status=403, text="Forbidden")

    ws = web.WebSocketResponse()
    await ws.prepare(request)

    cwd = chapter_dir(request.query.get("chapter", ""))
    rows = int(request.query.get("rows", 30))
    cols = int(request.query.get("cols", 100))
    proc = PtyProcess.spawn(SHELL, cwd=str(cwd), dimensions=(rows, cols))
    loop = asyncio.get_running_loop()

    def pump_output():
        while True:
            try:
                data = proc.read(4096)
            except Exception:
                break
            if data:
                asyncio.run_coroutine_threadsafe(ws.send_str(data), loop)
            elif not proc.isalive():
                break
        asyncio.run_coroutine_threadsafe(ws.close(), loop)

    threading.Thread(target=pump_output, daemon=True).start()

    async for msg in ws:
        if msg.type != web.WSMsgType.TEXT:
            continue
        m = json.loads(msg.data)
        if m.get("t") == "in":
            proc.write(m["d"])
        elif m.get("t") == "size":
            proc.setwinsize(int(m["rows"]), int(m["cols"]))

    try:
        proc.terminate(force=True)
    except Exception:
        pass
    return ws


@web.middleware
async def hide_private_files(request, handler):
    # never serve .env, .git, .venv or any other dot-file
    if any(part.startswith(".") for part in request.path.split("/") if part):
        return web.Response(status=404, text="Not found")
    return await handler(request)


async def home(request):
    raise web.HTTPFound("/index.html")


async def quiet_disconnects(app):
    # On Windows, Python prints a scary ConnectionResetError whenever the browser
    # closes a connection early (for example when you skip around in a video). It is harmless.
    loop = asyncio.get_running_loop()
    default = loop.get_exception_handler()
    def handler(loop, context):
        if isinstance(context.get("exception"), (ConnectionResetError, ConnectionAbortedError)):
            return
        if default is None:
            loop.default_exception_handler(context)
        else:
            default(loop, context)
    loop.set_exception_handler(handler)


def main():
    app = web.Application(middlewares=[hide_private_files])
    app.on_startup.append(quiet_disconnects)
    app.router.add_get("/terminal", terminal)
    app.router.add_get("/", home)
    app.router.add_static("/", ROOT)
    print(f"Course terminal running. Open {ORIGIN}/index.html  (close this window to stop it)")
    if "--no-browser" not in sys.argv:
        webbrowser.open(f"{ORIGIN}/index.html")
    web.run_app(app, host=HOST, port=PORT, print=None)


if __name__ == "__main__":
    main()
