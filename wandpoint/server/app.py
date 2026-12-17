"""aiohttp application: HTTPS phone page + WSS telemetry, HTTP setup page + local HUD.

Sites
-----
https://<lan-ip>:8443/        phone touch deck (secure context for IMU permissions)
wss://<lan-ip>:8443/ws        phone telemetry
http://<lan-ip>:8080/         onboarding page (download + trust the local CA)
http://127.0.0.1:8080/hud     desktop HUD (loopback only)
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Protocol

from aiohttp import WSMsgType, web

from wandpoint import WEB_CLIENT_DIR
from wandpoint.protocol import PingPacket, ProtocolError, decode, encode_pong
from wandpoint.server.certs import CertPaths, ensure_server_cert, server_ssl_context
from wandpoint.server.netinfo import all_lan_ips, hostname
from wandpoint.server.qr import svg_qr

_ASSET_RE = re.compile(r'(?P<attr>(?:href|src)=")(?P<prefix>/(?:hud/)?static/)(?P<name>[\w./-]+?)(?P<q>\?v=\w+)?"')


def versioned_page(page: Path, prefix: str, asset_dir: Path) -> web.Response:
    """Serve an HTML page whose CSS/JS links carry the file's modification time (``?v=...``).

    The page itself is never cached, but Safari caches the scripts and stylesheets it links to and
    can keep using an old copy after an update (an old stylesheet on a new page scrambles the
    layout). A changed file gets a new URL, so a reload always fetches the current one."""
    def stamp(m: re.Match[str]) -> str:
        if m.group("prefix") != prefix:
            return m.group(0)
        f = asset_dir / m.group("name")
        if not f.is_file():
            return m.group(0)
        return f'{m.group("attr")}{prefix}{m.group("name")}?v={f.stat().st_mtime_ns:x}"'

    html = _ASSET_RE.sub(stamp, page.read_text(encoding="utf-8"))
    return web.Response(text=html, content_type="text/html", headers={"Cache-Control": "no-store"})


async def _revalidate_static(request: web.Request, response: web.StreamResponse) -> None:
    """Static files may be cached but must be re-checked (cheap 304s on the LAN)."""
    if "/static/" in request.path:
        response.headers["Cache-Control"] = "no-cache"

log = logging.getLogger(__name__)


class EngineLike(Protocol):
    def on_phone_connected(self, info: dict[str, Any]) -> None: ...
    def on_phone_disconnected(self) -> None: ...
    def handle_packet(self, pkt: Any) -> None: ...
    def phone_status(self) -> dict[str, Any]: ...
    def hud_snapshot(self) -> dict[str, Any]: ...
    def hud_command(self, cmd: dict[str, Any]) -> dict[str, Any]: ...


FrameProvider = Callable[[], bytes | None]


@dataclass
class ServerInfo:
    lan_ips: list[str]
    https_port: int
    http_port: int
    cert_paths: CertPaths

    @property
    def phone_url(self) -> str:
        ip = self.lan_ips[0] if self.lan_ips else "127.0.0.1"
        return f"https://{ip}:{self.https_port}/"

    @property
    def setup_url(self) -> str:
        ip = self.lan_ips[0] if self.lan_ips else "127.0.0.1"
        return f"http://{ip}:{self.http_port}/"

    @property
    def hud_url(self) -> str:
        return f"http://127.0.0.1:{self.http_port}/hud"


@dataclass
class PhoneSession:
    ws: web.WebSocketResponse
    remote: str
    connected_s: float = field(default_factory=time.perf_counter)
    rx_packets: int = 0
    rx_errors: int = 0


class WandServer:
    def __init__(
        self,
        engine: EngineLike,
        *,
        host: str = "0.0.0.0",
        https_port: int = 8443,
        http_port: int = 8080,
        cert_dir: Path,
        frame_provider: FrameProvider | None = None,
        status_hz: float = 5.0,
        hud_hz: float = 15.0,
        lan_ips: list[str] | None = None,
    ) -> None:
        self.engine = engine
        self.host = host
        self.frame_provider = frame_provider
        self.status_hz = status_hz
        self.hud_hz = hud_hz
        paths = CertPaths(cert_dir)
        ips = lan_ips if lan_ips is not None else all_lan_ips()
        ensure_server_cert(paths, ips, [hostname(), f"{hostname()}.local"])
        self.info = ServerInfo(ips, https_port, http_port, paths)
        self.phone: PhoneSession | None = None
        self._runners: list[web.AppRunner] = []
        self._tasks: list[asyncio.Task[None]] = []
        self._hud_clients: set[web.WebSocketResponse] = set()
        self._closing = asyncio.Event()
        self.bound_ports: dict[str, int] = {}

    # ------------------------------------------------------------------ apps
    def _https_app(self) -> web.Application:
        app = web.Application()
        app.router.add_get("/", self._phone_index)
        app.router.add_get("/ws", self._phone_ws)
        app.router.add_get("/WandPoint-CA.cer", self._ca_cert)
        app.router.add_static("/static/", WEB_CLIENT_DIR, show_index=False)
        app.on_response_prepare.append(_revalidate_static)
        return app

    def _http_app(self) -> web.Application:
        app = web.Application(middlewares=[self._loopback_guard])
        app.router.add_get("/", self._setup_page)
        app.router.add_get("/WandPoint-CA.cer", self._ca_cert)
        app.router.add_get("/qr.svg", self._qr_svg)
        app.router.add_get("/hud", self._hud_index)
        app.router.add_get("/hud/ws", self._hud_ws)
        app.router.add_get("/hud/video.mjpg", self._hud_video)
        app.router.add_static("/hud/static/", WEB_CLIENT_DIR / "hud", show_index=False)
        app.on_response_prepare.append(_revalidate_static)
        return app

    @web.middleware
    async def _loopback_guard(
        self, request: web.Request, handler: Callable[[web.Request], Awaitable[web.StreamResponse]]
    ) -> web.StreamResponse:
        if request.path.startswith("/hud") and request.remote not in ("127.0.0.1", "::1"):
            raise web.HTTPForbidden(text="The HUD is only available on this PC.")
        return await handler(request)

    # -------------------------------------------------------------- lifecycle
    async def start(self) -> None:
        ssl_ctx = server_ssl_context(self.info.cert_paths)
        for app, port, ssl, key in (
            (self._https_app(), self.info.https_port, ssl_ctx, "https"),
            (self._http_app(), self.info.http_port, None, "http"),
        ):
            runner = web.AppRunner(app, access_log=None)
            await runner.setup()
            site = web.TCPSite(runner, self.host, port, ssl_context=ssl, reuse_address=True)
            await site.start()
            self._runners.append(runner)
            server = site._server  # noqa: SLF001 - aiohttp exposes no public accessor for bound sockets
            sockets = getattr(server, "sockets", None) or []
            self.bound_ports[key] = sockets[0].getsockname()[1] if sockets else port
        if self.bound_ports.get("https"):
            self.info.https_port = self.bound_ports["https"]
        if self.bound_ports.get("http"):
            self.info.http_port = self.bound_ports["http"]
        self._tasks.append(asyncio.create_task(self._status_loop(), name="phone-status"))
        self._tasks.append(asyncio.create_task(self._hud_loop(), name="hud-push"))
        log.info("phone page  %s", self.info.phone_url)
        log.info("setup page  %s", self.info.setup_url)
        log.info("desktop HUD %s", self.info.hud_url)

    async def stop(self) -> None:
        self._closing.set()
        for t in self._tasks:
            t.cancel()
        for t in self._tasks:
            try:
                await t
            except asyncio.CancelledError:
                pass
        self._tasks.clear()
        if self.phone is not None:
            await self.phone.ws.close()
        for ws in list(self._hud_clients):
            await ws.close()
        for r in self._runners:
            await r.cleanup()
        self._runners.clear()

    # ------------------------------------------------------------ phone side
    async def _phone_index(self, request: web.Request) -> web.StreamResponse:
        return versioned_page(WEB_CLIENT_DIR / "index.html", "/static/", WEB_CLIENT_DIR)

    async def _ca_cert(self, request: web.Request) -> web.StreamResponse:
        return web.Response(
            body=self.info.cert_paths.ca_der.read_bytes(),
            content_type="application/x-x509-ca-cert",
            headers={"Content-Disposition": 'attachment; filename="WandPoint-CA.cer"'},
        )

    async def _phone_ws(self, request: web.Request) -> web.StreamResponse:
        ws = web.WebSocketResponse(heartbeat=5.0, max_msg_size=1 << 16, compress=False)
        await ws.prepare(request)
        if self.phone is not None:
            log.info("new phone connection replaces %s", self.phone.remote)
            await self.phone.ws.close(message=b"replaced")
        session = PhoneSession(ws, str(request.remote))
        self.phone = session
        self.engine.on_phone_connected({"remote": session.remote, "ua": request.headers.get("User-Agent", "")})
        log.info("phone connected from %s", session.remote)
        try:
            async for msg in ws:
                if msg.type == WSMsgType.BINARY:
                    recv = time.perf_counter()
                    try:
                        pkt = decode(msg.data, recv)
                    except ProtocolError as exc:
                        session.rx_errors += 1
                        if session.rx_errors < 10:
                            log.warning("bad packet: %s", exc)
                        continue
                    session.rx_packets += 1
                    if isinstance(pkt, PingPacket):
                        await ws.send_bytes(encode_pong(pkt.seq, pkt.t_ms, time.perf_counter() * 1000.0))
                    self.engine.handle_packet(pkt)
                elif msg.type == WSMsgType.TEXT:
                    self._phone_text(msg.data)
                elif msg.type == WSMsgType.ERROR:
                    log.warning("phone websocket error: %s", ws.exception())
        finally:
            if self.phone is session:
                self.phone = None
                self.engine.on_phone_disconnected()
            log.info("phone disconnected (%d packets)", session.rx_packets)
        return ws

    def _phone_text(self, data: str) -> None:
        try:
            msg = json.loads(data)
        except json.JSONDecodeError:
            return
        if msg.get("type") == "hello":
            log.info("phone hello: %s", {k: v for k, v in msg.items() if k != "type"})
            hook = getattr(self.engine, "on_phone_hello", None)
            if hook is not None:
                hook(msg)

    async def _status_loop(self) -> None:
        period = 1.0 / max(self.status_hz, 0.5)
        while True:
            await asyncio.sleep(period)
            phone = self.phone
            if phone is None or phone.ws.closed:
                continue
            try:
                await phone.ws.send_str(json.dumps({"type": "status", **self.engine.phone_status()}))
            except (ConnectionResetError, RuntimeError):
                continue

    # -------------------------------------------------------------- HUD side
    async def _setup_page(self, request: web.Request) -> web.StreamResponse:
        html = (WEB_CLIENT_DIR / "setup.html").read_text(encoding="utf-8")
        html = html.replace("{{PHONE_URL}}", self.info.phone_url).replace("{{SETUP_URL}}", self.info.setup_url)
        return web.Response(text=html, content_type="text/html")

    async def _qr_svg(self, request: web.Request) -> web.StreamResponse:
        target = self.info.setup_url if request.query.get("what") == "setup" else self.info.phone_url
        return web.Response(text=svg_qr(target), content_type="image/svg+xml")

    async def _hud_index(self, request: web.Request) -> web.StreamResponse:
        return versioned_page(WEB_CLIENT_DIR / "hud" / "index.html", "/hud/static/", WEB_CLIENT_DIR / "hud")

    async def _hud_ws(self, request: web.Request) -> web.StreamResponse:
        ws = web.WebSocketResponse(heartbeat=10.0)
        await ws.prepare(request)
        self._hud_clients.add(ws)
        await ws.send_str(json.dumps({
            "type": "hello",
            "phone_url": self.info.phone_url,
            "setup_url": self.info.setup_url,
        }))
        try:
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    try:
                        cmd = json.loads(msg.data)
                    except json.JSONDecodeError:
                        continue
                    reply = self.engine.hud_command(cmd)
                    await ws.send_str(json.dumps({"type": "reply", "cmd": cmd.get("cmd"), **reply}))
        finally:
            self._hud_clients.discard(ws)
        return ws

    async def _hud_loop(self) -> None:
        period = 1.0 / max(self.hud_hz, 1.0)
        while True:
            await asyncio.sleep(period)
            if not self._hud_clients:
                continue
            snap = self.engine.hud_snapshot()
            snap["type"] = "snapshot"
            snap["phone_connected"] = self.phone is not None
            payload = json.dumps(snap)
            for ws in list(self._hud_clients):
                if ws.closed:
                    self._hud_clients.discard(ws)
                    continue
                try:
                    await ws.send_str(payload)
                except (ConnectionResetError, RuntimeError):
                    self._hud_clients.discard(ws)

    async def _hud_video(self, request: web.Request) -> web.StreamResponse:
        boundary = "wandframe"
        resp = web.StreamResponse(headers={
            "Content-Type": f"multipart/x-mixed-replace; boundary={boundary}",
            "Cache-Control": "no-store",
        })
        await resp.prepare(request)
        last: bytes | None = None
        try:
            while not self._closing.is_set():
                transport = request.transport
                if transport is None or transport.is_closing():
                    break
                frame = self.frame_provider() if self.frame_provider else None
                if frame is not None and frame is not last:
                    last = frame
                    await resp.write(
                        f"--{boundary}\r\nContent-Type: image/jpeg\r\nContent-Length: {len(frame)}\r\n\r\n".encode()
                        + frame + b"\r\n"
                    )
                await asyncio.sleep(1.0 / 30.0)
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        return resp
