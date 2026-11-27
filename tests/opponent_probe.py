"""独立探针：等待对手落子时的「容错着法匹配」。

不碰屏幕、不启动引擎，只验证 `controller._match_move` 的判定：
  1. 精确识别 → 命中
  2. 有 1 格低置信误读（高亮/动画）→ 仍命中
  3. 有 1 格「高置信」误读 → 仍命中（它比"没走"解释得更好）
  4. 棋盘没变、只是两格误读 → 不许凭空造出走子
  5. 王车易位（一次改 4 格）→ 命中
  6. 升变 → 命中
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "app"))

import chess

from controller import _grid_diff, _match_move
from geometry import board_to_labels_grid

THR = 0.62
fails: list[str] = []


def conf_all(value: float = 0.95) -> list[list[float]]:
    return [[value] * 8 for _ in range(8)]


def grid_of(board: chess.Board, orientation: str = "white_bottom") -> list[list[str]]:
    return board_to_labels_grid(board, orientation)


def after(board: chess.Board, uci: str) -> chess.Board:
    copy = board.copy(stack=False)
    copy.push(chess.Move.from_uci(uci))
    return copy


def check(tag: str, ok: bool, detail: str = "") -> None:
    print(f"  {'✓' if ok else '✗'} {tag}" + (f"  {detail}" if detail else ""))
    if not ok:
        fails.append(tag)


print("=== 1. 精确识别 ===")
board = chess.Board()
grid = grid_of(after(board, "e2e4"))
mv, diff = _match_move(board, grid, conf_all(), "white_bottom", THR)
check("e2e4 命中", mv is not None and mv.uci() == "e2e4", f"mv={mv} diff={diff}")

print("\n=== 2. 1 格低置信误读（高亮/动画）===")
noisy = [row[:] for row in grid]
noisy[3][1] = "n"                     # 一个不该有的马
conf = conf_all()
conf[3][1] = 0.30                     # 但识别自己也不确定
mv, diff = _match_move(board, noisy, conf, "white_bottom", THR)
check("仍命中 e2e4", mv is not None and mv.uci() == "e2e4", f"mv={mv} diff={diff}")

print("\n=== 3. 1 格高置信误读 ===")
noisy2 = [row[:] for row in grid]
noisy2[3][1] = "n"
mv, diff = _match_move(board, noisy2, conf_all(), "white_bottom", THR)
check("仍命中 e2e4", mv is not None and mv.uci() == "e2e4", f"mv={mv} diff={diff}")

print("\n=== 4. 棋盘没变，只有两格误读 → 不许造走子 ===")
still = grid_of(board)
still[3][1] = "n"
still[5][6] = "q"
mv, diff = _match_move(board, still, conf_all(), "white_bottom", THR)
check("不报走子", mv is None, f"mv={mv} diff={diff}")

print("\n=== 5. 王车易位（一次改 4 格）===")
castle = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
castle.turn = chess.BLACK
castle.push(chess.Move.from_uci("e8g8"))
grid = grid_of(castle)
pre = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
pre.turn = chess.BLACK
mv, diff = _match_move(pre, grid, conf_all(), "white_bottom", THR)
check("e8g8 命中", mv is not None and mv.uci() == "e8g8", f"mv={mv} diff={diff}")

print("\n=== 6. 升变 ===")
promo = chess.Board("8/4P3/8/8/8/8/8/K6k w - - 0 1")
pre_promo = promo.copy(stack=False)
promo.push(chess.Move.from_uci("e7e8q"))
grid = grid_of(promo)
mv, diff = _match_move(pre_promo, grid, conf_all(), "white_bottom", THR)
check("e7e8q 命中", mv is not None and mv.uci() == "e7e8q", f"mv={mv} diff={diff}")

print("\n=== 7. 执黑视角（棋盘上下翻转）===")
b2 = chess.Board()
b2.turn = chess.BLACK                      # 轮到黑方走（对手）
g2 = grid_of(after(b2, "e7e5"), "black_bottom")
mv, diff = _match_move(b2, g2, conf_all(), "black_bottom", THR)
check("黑方视角 e7e5 命中", mv is not None and mv.uci() == "e7e5", f"mv={mv} diff={diff}")

print("\n=== 8. _grid_diff 跳过低置信格 ===")
a = [["."] * 8 for _ in range(8)]
b = [["."] * 8 for _ in range(8)]
b[0][0] = "q"
c = conf_all()
check("高置信计入", _grid_diff(a, b, c, THR) == 1)
c[0][0] = 0.2
check("低置信跳过", _grid_diff(a, b, c, THR) == 0)

print()
if fails:
    for item in fails:
        print("FAIL:", item)
    print("\nOPPONENT PROBE FAIL")
    sys.exit(1)
print("OPPONENT PROBE OK")
