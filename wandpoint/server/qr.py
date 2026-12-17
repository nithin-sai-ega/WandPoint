"""QR codes for phone onboarding (terminal + SVG for the HUD)."""

from __future__ import annotations

import io

import qrcode
import qrcode.image.svg


def terminal_qr(data: str) -> str:
    """Render a QR code with Unicode half-blocks (2 modules per character row)."""
    qr = qrcode.QRCode(border=2, error_correction=qrcode.constants.ERROR_CORRECT_L)
    qr.add_data(data)
    qr.make(fit=True)
    matrix = qr.get_matrix()
    if len(matrix) % 2:
        matrix.append([False] * len(matrix[0]))
    lines = []
    for top, bottom in zip(matrix[0::2], matrix[1::2]):
        row = []
        for t, b in zip(top, bottom):
            # Dark modules are drawn as background (light-on-dark terminals scan better inverted).
            if t and b:
                row.append(" ")
            elif t:
                row.append("▄")
            elif b:
                row.append("▀")
            else:
                row.append("█")
        lines.append("".join(row))
    return "\n".join(lines)


def svg_qr(data: str) -> str:
    img = qrcode.make(data, image_factory=qrcode.image.svg.SvgPathImage, border=2)
    buf = io.BytesIO()
    img.save(buf)
    return buf.getvalue().decode("utf-8")
