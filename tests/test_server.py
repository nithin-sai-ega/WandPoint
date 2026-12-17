"""Milestone 1: TLS certificates, HTTPS/WSS server, onboarding and HUD endpoints."""

from __future__ import annotations

import asyncio
import json
import re
import ssl
import time

import aiohttp
import pytest
from cryptography import x509

from wandpoint.protocol import MsgType, PONG_STRUCT
from wandpoint.server.app import WandServer
from wandpoint.server.certs import CertPaths, client_ssl_context, ensure_server_cert
from wandpoint.server.qr import svg_qr, terminal_qr
from wandpoint.sim import PhoneSimulator, WandPose

from conftest import make_rig


def test_ca_and_leaf_certificates(tmp_path):
    paths = CertPaths(tmp_path)
    assert ensure_server_cert(paths, ["192.168.1.50"], ["mypc", "mypc.local"])
    leaf = x509.load_pem_x509_certificate(paths.leaf_cert.read_bytes())
    san = leaf.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    assert "192.168.1.50" in {str(i) for i in san.get_values_for_type(x509.IPAddress)}
    assert {"localhost", "mypc.local"} <= set(san.get_values_for_type(x509.DNSName))
    assert (leaf.not_valid_after_utc - leaf.not_valid_before_utc).days <= 398  # Apple limit
    assert paths.ca_der.read_bytes()[:1] == b"\x30"  # DER
    # Same IPs: no re-issue. New IP: re-issued, CA unchanged.
    ca_before = paths.ca_cert.read_bytes()
    assert not ensure_server_cert(paths, ["192.168.1.50"], ["mypc", "mypc.local"])
    assert ensure_server_cert(paths, ["10.0.0.7"], ["mypc"])
    assert paths.ca_cert.read_bytes() == ca_before


def test_qr_rendering():
    assert "<svg" in svg_qr("https://192.168.1.2:8443/")
    art = terminal_qr("https://192.168.1.2:8443/")
    assert len(art.splitlines()) > 10


@pytest.fixture
def server_rig(tmp_path):
    rig = make_rig(clock=time.perf_counter)  # live packets carry real perf_counter receive times
    rig.engine.on_phone_disconnected()  # the server drives connect/disconnect
    srv = WandServer(rig.engine, host="127.0.0.1", https_port=0, http_port=0, cert_dir=tmp_path,
                     frame_provider=lambda: b"\xff\xd8fakejpeg\xff\xd9", lan_ips=["127.0.0.1"], status_hz=20, hud_hz=20)
    return rig, srv


def test_https_wss_end_to_end(server_rig):
    rig, srv = server_rig

    async def scenario():
        await srv.start()
        try:
            ctx = client_ssl_context(srv.info.cert_paths)
            ctx.check_hostname = True
            https = f"https://127.0.0.1:{srv.info.https_port}"
            http = f"http://127.0.0.1:{srv.info.http_port}"
            async with aiohttp.ClientSession() as s:
                async with s.get(https + "/", ssl=ctx) as r:
                    page = await r.text()
                    assert r.status == 200 and "WandPoint" in page
                    assert r.headers["Cache-Control"] == "no-store"
                    # Asset links carry a version so Safari never pairs a new page with an old stylesheet.
                    m = re.search(r'href="(/static/style\.css\?v=\w+)"', page)
                    assert m and re.search(r'src="/static/app\.js\?v=\w+"', page)
                async with s.get(https + m.group(1), ssl=ctx) as r:
                    assert r.status == 200 and r.headers["Cache-Control"] == "no-cache"
                    assert "grid-template-areas" in await r.text()
                async with s.get(https + "/static/app.js", ssl=ctx) as r:
                    assert r.status == 200
                async with s.get(http + "/") as r:
                    page = await r.text()
                    assert "WandPoint-CA.cer" in page and srv.info.phone_url in page
                async with s.get(http + "/WandPoint-CA.cer") as r:
                    assert r.headers["Content-Type"] == "application/x-x509-ca-cert"
                async with s.get(http + "/qr.svg") as r:
                    assert "<svg" in await r.text()
                async with s.get(http + "/hud") as r:
                    assert r.status == 200 and re.search(r'src="/hud/static/hud\.js\?v=\w+"', await r.text())

                sim = PhoneSimulator()
                async with s.ws_connect(f"wss://127.0.0.1:{srv.info.https_port}/ws", ssl=ctx) as ws:
                    for i in range(30):
                        await ws.send_bytes(sim.imu(WandPose(-i * 0.3, 15)).encode())
                        await asyncio.sleep(0.005)
                    await ws.send_bytes(sim.ping(9.0).encode())
                    got_pong = got_status = False
                    for _ in range(20):
                        msg = await ws.receive(timeout=2.0)
                        if msg.type == aiohttp.WSMsgType.BINARY and msg.data[0] == MsgType.PONG:
                            assert PONG_STRUCT.unpack(msg.data)[2] == sim.seq
                            got_pong = True
                        elif msg.type == aiohttp.WSMsgType.TEXT:
                            st = json.loads(msg.data)
                            assert st["type"] == "status" and st["state"] == "AIMING"
                            got_status = True
                        if got_pong and got_status:
                            break
                    assert got_pong and got_status
                    assert rig.engine.connected and rig.engine.packets >= 30
                    assert rig.backend.of_kind("move"), "IMU stream must move the (recorded) cursor"

                    async with s.ws_connect(http.replace("http", "ws") + "/hud/ws") as hud:
                        hello = json.loads((await hud.receive(timeout=2)).data)
                        assert hello["type"] == "hello"
                        snap = json.loads((await hud.receive(timeout=2)).data)
                        assert snap["type"] == "snapshot" and snap["phone_connected"]
                        await hud.send_str(json.dumps({"cmd": "set_mode", "mode": "IMU_ONLY"}))
                        for _ in range(10):
                            m = json.loads((await hud.receive(timeout=2)).data)
                            if m["type"] == "reply":
                                assert m["ok"] and m["mode"] == "IMU_ONLY"
                                break
                async with s.get(http + "/hud/video.mjpg") as r:
                    chunk = await r.content.read(64)
                    assert b"--wandframe" in chunk
            await asyncio.sleep(0.1)
            assert not rig.engine.connected  # socket closed -> engine told
        finally:
            await srv.stop()

    asyncio.run(scenario())


def test_untrusted_client_is_rejected(server_rig):
    rig, srv = server_rig

    async def scenario():
        await srv.start()
        try:
            async with aiohttp.ClientSession() as s:
                with pytest.raises(aiohttp.ClientConnectorCertificateError):
                    await s.get(f"https://127.0.0.1:{srv.info.https_port}/", ssl=ssl.create_default_context())
        finally:
            await srv.stop()

    asyncio.run(scenario())
