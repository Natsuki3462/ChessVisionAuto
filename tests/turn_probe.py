"""独立探针：开局轮次推断（执黑时不许抢先走）。

1. 开局局面：无论我方执黑执白，都必须是白方先走
2. 非开局局面：仍按「轮到我方」处理（保持原行为）
3. 执白 + 开局：仍然是我方（白）走
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "app"))

import chess

from controller import _START_FEN, _infer_start_turn

fails: list[str] = []


def check(tag: str, ok: bool, detail: str = "") -> None:
    print(f"  {'✓' if ok else '✗'} {tag}" + (f"  {detail}" if detail else ""))
    if not ok:
        fails.append(tag)


START = chess.Board()
AFTER_E4 = chess.Board()
AFTER_E4.push(chess.Move.from_uci("e2e4"))

print("=== 1. 开局局面 → 白方先走 ===")
check("_START_FEN 与标准开局一致", START.board_fen() == _START_FEN)
check("执黑 + 开局 → 白方", _infer_start_turn(START, chess.BLACK) == chess.WHITE)
check("执白 + 开局 → 白方", _infer_start_turn(START, chess.WHITE) == chess.WHITE)

print("\n=== 2. 非开局局面 → 仍按「轮到我方」 ===")
check("执黑 + 1.e4 之后 → 黑方",
      _infer_start_turn(AFTER_E4, chess.BLACK) == chess.BLACK)
check("执白 + 1.e4 之后 → 白方（保持原行为）",
      _infer_start_turn(AFTER_E4, chess.WHITE) == chess.WHITE)

print("\n=== 3. 中局局面 ===")
MID = chess.Board("r4rk1/p2q2bp/bpn5/2pppp2/7B/P1NP1N1P/1PP2PP1/R2Q1RK1 w - - 0 1")
check("执黑 + 中局 → 黑方", _infer_start_turn(MID, chess.BLACK) == chess.BLACK)
check("执白 + 中局 → 白方", _infer_start_turn(MID, chess.WHITE) == chess.WHITE)

print("\n=== 4. 关键回归：执黑时不会替白方先走 ===")
turn = _infer_start_turn(START, chess.BLACK)
check("轮次是白方（我方执黑要等待）", turn == chess.WHITE,
      f"turn={'白' if turn else '黑'}")
check("此时不该由我方落子", turn != chess.BLACK)

print()
if fails:
    for item in fails:
        print("FAIL:", item)
    print("\nTURN PROBE FAIL")
    sys.exit(1)
print("TURN PROBE OK")
