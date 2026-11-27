"""Offline self-test: synthetic board -> profile -> recognition, geometry, engine."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))

import chess
from PIL import Image, ImageDraw, ImageFont

from common import load_config
from engine import Stockfish
from geometry import grid_from_square, square_from_grid
from recognizer import BoardRecognizer, save_profile

START_WHITE_BOTTOM = [
    list("rnbqkbnr"),
    list("p" * 8),
    list("." * 8),
    list("." * 8),
    list("." * 8),
    list("." * 8),
    list("P" * 8),
    list("RNBQKBNR"),
]


def draw_board(grid, cell: int = 64) -> Image.Image:
    side = cell * 8
    img = Image.new("RGB", (side, side), (0, 0, 0))
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default(size=36)
    except TypeError:
        font = ImageFont.load_default()
    for r in range(8):
        for c in range(8):
            light = (r + c) % 2 == 0
            x, y = c * cell, r * cell
            d.rectangle((x, y, x + cell - 1, y + cell - 1),
                        fill=(238, 238, 210) if light else (118, 150, 86))
            lab = grid[r][c]
            if lab != ".":
                color = (20, 20, 20) if lab.isupper() else (245, 245, 245)
                d.text((x + cell // 2 - 9, y + cell // 2 - 14), lab, fill=color, font=font)
    return img


def main() -> None:
    img = draw_board(START_WHITE_BOTTOM)
    roi = {"x": 0, "y": 0, "w": img.width, "h": img.height}
    folder = save_profile("selftest", img, roi, START_WHITE_BOTTOM, "white_bottom")
    rec = BoardRecognizer(folder)
    grid, conf = rec.recognize(img, roi)
    assert grid == START_WHITE_BOTTOM, f"recognition mismatch: {grid}"
    assert min(min(row) for row in conf) > 0.6, "confidence too low"
    print("PASS: profile save/load + recognition (64/64, min conf ~1.0)")

    for orientation in ("white_bottom", "black_bottom"):
        for sq in chess.SQUARES:
            r, c = grid_from_square(sq, orientation)
            assert square_from_grid(r, c, orientation) == sq
    print("PASS: geometry round-trip both orientations")

    cfg = load_config()
    sf = Stockfish(cfg["engine_path"], threads=1, hash_mb=32)
    move, info = sf.best_move(chess.Board(), 200)
    assert move in chess.Board().legal_moves
    print(f"PASS: Stockfish best move = {move.uci()} depth={info.get('depth')}")
    sf.quit()


if __name__ == "__main__":
    main()
