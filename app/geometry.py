"""Board grid <-> chess squares <-> screen coordinates."""
from __future__ import annotations

from typing import Iterable

import chess

# orientation: "white_bottom" or "black_bottom"
# grid row 0 is the TOP row on screen, col 0 is the LEFT column.


def square_from_grid(row: int, col: int, orientation: str) -> chess.Square:
    if not (0 <= row < 8 and 0 <= col < 8):
        raise ValueError(f"grid index out of range: {row},{col}")
    if orientation == "white_bottom":
        return chess.square(col, 7 - row)
    if orientation == "black_bottom":
        return chess.square(7 - col, row)
    raise ValueError(f"unknown orientation: {orientation}")


def grid_from_square(sq: chess.Square, orientation: str) -> tuple[int, int]:
    f, r = chess.square_file(sq), chess.square_rank(sq)
    if orientation == "white_bottom":
        return 7 - r, f
    if orientation == "black_bottom":
        return r, 7 - f
    raise ValueError(f"unknown orientation: {orientation}")


def labels_grid_to_board(grid: Iterable[Iterable[str]], orientation: str) -> chess.Board:
    board = chess.Board(None)
    for row in range(8):
        for col in range(8):
            label = grid[row][col]
            if label and label != ".":
                board.set_piece_at(square_from_grid(row, col, orientation), chess.Piece.from_symbol(label))
    return board


def normalize_roi(rect: dict | None) -> dict | None:
    if not rect:
        return None
    x, y = int(rect["x"]), int(rect["y"])
    w, h = int(rect["w"]), int(rect["h"])
    if w < 40 or h < 40:
        return None
    return {"x": x, "y": y, "w": w, "h": h}


def cell_rect(roi: dict, row: int, col: int) -> tuple[int, int, int, int]:
    cw, ch = roi["w"] / 8.0, roi["h"] / 8.0
    x = int(round(roi["x"] + col * cw))
    y = int(round(roi["y"] + row * ch))
    w = int(round(roi["x"] + (col + 1) * cw)) - x
    h = int(round(roi["y"] + (row + 1) * ch)) - y
    return x, y, max(1, w), max(1, h)


def cell_center(roi: dict, row: int, col: int) -> tuple[int, int]:
    cw, ch = roi["w"] / 8.0, roi["h"] / 8.0
    return (
        int(round(roi["x"] + (col + 0.5) * cw)),
        int(round(roi["y"] + (row + 0.5) * ch)),
    )


def square_to_screen(sq: chess.Square, roi: dict, orientation: str) -> tuple[int, int]:
    row, col = grid_from_square(sq, orientation)
    return cell_center(roi, row, col)


def board_to_labels_grid(board: chess.Board, orientation: str) -> list[list[str]]:
    """Render a chess.Board into screen-oriented 8x8 labels (internal mode display)."""
    grid = [["." for _ in range(8)] for _ in range(8)]
    for sq in chess.SQUARES:
        piece = board.piece_at(sq)
        if piece is None:
            continue
        row, col = grid_from_square(sq, orientation)
        grid[row][col] = piece.symbol()
    return grid
