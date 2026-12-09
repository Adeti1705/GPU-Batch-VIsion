#!/usr/bin/env python3
"""Converts PGM images to PNG (no third-party packages needed).

For every image_NNNN_input.pgm / image_NNNN_edges.pgm pair in a directory this
writes image_NNNN_comparison.png (input on the left, edges on the right).
Usage: python3 scripts/pgm_to_png.py artifacts/output
"""
import glob
import os
import struct
import sys
import zlib


def read_pgm(path):
    with open(path, "rb") as f:
        data = f.read()
    tokens, pos = [], 0
    while len(tokens) < 4:
        while data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b"#":
            pos = data.index(b"\n", pos) + 1
            continue
        end = pos
        while not data[end:end + 1].isspace():
            end += 1
        tokens.append(data[pos:end])
        pos = end
    pos += 1  # Single whitespace after maxval.
    width, height = int(tokens[1]), int(tokens[2])
    return width, height, data[pos:pos + width * height]


def write_png(path, width, height, pixels):
    def chunk(tag, body):
        crc = zlib.crc32(tag + body) & 0xFFFFFFFF
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", crc)

    raw = b"".join(b"\x00" + pixels[y * width:(y + 1) * width]
                   for y in range(height))
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0,
                                           0, 0)))
        f.write(chunk(b"IDAT", zlib.compress(raw, 6)))
        f.write(chunk(b"IEND", b""))


def main():
    directory = sys.argv[1] if len(sys.argv) > 1 else "artifacts/output"
    inputs = sorted(glob.glob(os.path.join(directory, "*_input.pgm")))
    if not inputs:
        print("No *_input.pgm files found in", directory)
        return 1
    for in_path in inputs:
        edge_path = in_path.replace("_input.pgm", "_edges.pgm")
        if not os.path.exists(edge_path):
            continue
        w, h, a = read_pgm(in_path)
        _, _, b = read_pgm(edge_path)
        rows = [a[y * w:(y + 1) * w] + b[y * w:(y + 1) * w] for y in range(h)]
        out_path = in_path.replace("_input.pgm", "_comparison.png")
        write_png(out_path, 2 * w, h, b"".join(rows))
        print("Wrote", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
