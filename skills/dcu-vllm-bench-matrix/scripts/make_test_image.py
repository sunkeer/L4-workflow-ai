#!/usr/bin/env python3
"""Generate a deterministic test image: 3 red circles (top-left band) + 2 blue squares
(bottom-right band) on white background. Pure stdlib PNG writer (no PIL needed)."""
import struct
import zlib

W = H = 448
WHITE = (255, 255, 255)
RED = (220, 30, 30)
BLUE = (30, 60, 220)

px = [[WHITE] * W for _ in range(H)]


def fill_circle(cx, cy, r, color):
    r2 = r * r
    for y in range(max(0, cy - r), min(H, cy + r + 1)):
        dy = y - cy
        for x in range(max(0, cx - r), min(W, cx + r + 1)):
            dx = x - cx
            if dx * dx + dy * dy <= r2:
                px[y][x] = color


def fill_rect(x0, y0, x1, y1, color):
    for y in range(max(0, y0), min(H, y1)):
        for x in range(max(0, x0), min(W, x1)):
            px[y][x] = color


# three red circles, upper band
fill_circle(90, 100, 45, RED)
fill_circle(224, 100, 45, RED)
fill_circle(358, 100, 45, RED)
# two blue squares, lower band
fill_rect(140, 280, 220, 360, BLUE)
fill_rect(260, 280, 340, 360, BLUE)


def chunk(tag: bytes, data: bytes) -> bytes:
    return (struct.pack(">I", len(data)) + tag + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))


raw = bytearray()
for y in range(H):
    raw.append(0)
    for x in range(W):
        raw.extend(px[y][x])

png = b"\x89PNG\r\n\x1a\n"
png += chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0))
png += chunk(b"IDAT", zlib.compress(bytes(raw), 9))
png += chunk(b"IEND", b"")

with open("moe_shape_test.png", "wb") as fh:
    fh.write(png)
print("wrote moe_shape_test.png", len(png), "bytes;", W, "x", H)
