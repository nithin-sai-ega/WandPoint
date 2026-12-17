import pytest

from wandpoint.protocol import (
    IMU_STRUCT, Button, ButtonAction, ButtonPacket, ImuFlags, ImuPacket, PingPacket, ProtocolError, ScrollPacket,
    ScrollPhase, decode, encode_pong, PONG_STRUCT, MsgType,
)


def test_imu_roundtrip():
    p = ImuPacket(ImuFlags.LEFT_DOWN | ImuFlags.ORIENTATION_VALID, 65535, 12345.678,
                  (0.1, -0.2, 0.3), (0.0, 9.8, 0.4), (1.5, -2.5, 3.5), 16.6, (350.0, 20.0, -4.0))
    raw = p.encode()
    assert len(raw) == 64
    q = decode(raw, 1.0)
    assert isinstance(q, ImuPacket)
    assert q.flags == p.flags and q.seq == 65535 and q.t_ms == pytest.approx(12345.678)
    assert q.ori == pytest.approx(p.ori, abs=1e-4)
    assert q.rot == pytest.approx(p.rot, abs=1e-5)
    assert q.recv_s == 1.0


@pytest.mark.parametrize("pkt", [
    ButtonPacket(Button.RIGHT, ButtonAction.UP, 7, 99.5),
    ScrollPacket(ScrollPhase.MOMENTUM, 9, 100.0, -3.25, 12.5),
    PingPacket(3, 55.0, 12.5),
])
def test_small_packets_roundtrip(pkt):
    q = decode(pkt.encode())
    assert type(q) is type(pkt)
    for f in ("seq", "t_ms"):
        assert getattr(q, f) == pytest.approx(getattr(pkt, f))


def test_seq_wraps_to_16_bits():
    raw = ButtonPacket(Button.LEFT, ButtonAction.DOWN, 70000, 1.0).encode()
    assert decode(raw).seq == 70000 & 0xFFFF


def test_pong_layout():
    raw = encode_pong(5, 123.5, 999.0)
    v = PONG_STRUCT.unpack(raw)
    assert v[0] == MsgType.PONG and v[2] == 5 and v[3] == 123.5


@pytest.mark.parametrize("raw", [b"", b"\x99abc", IMU_STRUCT.pack(1, 0, 0, 0.0, *([0.0] * 13))[:-4], b"\x02\x09\x01\x00\x00\x00" + bytes(8)])
def test_bad_frames_raise(raw):
    with pytest.raises(ProtocolError):
        decode(raw)


def test_js_encoder_offsets_match():
    """The web client writes floats at 12 + 4*i; make sure struct agrees (no padding)."""
    js = (__import__("pathlib").Path(__file__).parents[1] / "web_client" / "app.js").read_text()
    assert "new ArrayBuffer(64)" in js and "12 + 4 * i" in js
    assert "new ArrayBuffer(14)" in js and "new ArrayBuffer(20)" in js and "new ArrayBuffer(16)" in js
    assert IMU_STRUCT.size == 64
