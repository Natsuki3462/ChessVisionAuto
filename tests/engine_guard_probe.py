"""独立探针：不可能局面不再让 Stockfish 崩掉。

1. `_material_problem` 能指出「9 个兵 / 3 个象 / 超过 16 子」这类问题
2. 正常局面返回 None（不误报）
3. 引擎遇到不可能局面时：重启一次仍失败 → 抛出 EngineTerminatedError；
   之后同一个对象还能正常给正常局面算棋（证明 restart 有效）
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "app"))

import chess
import chess.engine

from controller import _material_problem
from engine import Stockfish

fails: list[str] = []


def check(tag: str, ok: bool, detail: str = "") -> None:
    print(f"  {'✓' if ok else '✗'} {tag}" + (f"  {detail}" if detail else ""))
    if not ok:
        fails.append(tag)


print("=== 1. 不可能的局面必须被指出来 ===")
cases = [
    ("黑方 9 个兵", "rn1qkb1b/pp1bpppp/5P2/1Bpp4/8/8/PPPP1PPP/RNBQK1NR", "兵"),
    ("黑方 3 个象", "rnbqkbnb/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR", "象"),
    ("棋子总数 > 32", "rnbqkbnr/pppppppp/N7/q7/n3P3/q7/PPPP1PPP/RNBQKBNR", "棋子"),
]
for tag, fen, keyword in cases:
    board = chess.Board(fen)
    problem = _material_problem(board)
    check(tag, problem is not None and keyword in problem, str(problem))

print("\n=== 2. 正常局面不许误报 ===")
ok_fens = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR",
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR",
    "r4rk1/p2q2bp/bpn5/2pppp2/7B/P1NP1N1P/1PP2PP1/R2Q1RK1",
    "8/8/8/8/8/8/8/K6k",
    "QQQQQQQQ/8/8/8/8/8/8/K6k",             # 升变到极限：8 后 + 王，合法
]
for fen in ok_fens:
    board = chess.Board(fen)
    problem = _material_problem(board)
    check(fen[:24] + "…", problem is None, str(problem))

print("\n=== 3. 引擎：拒收后能自动重启并继续工作 ===")
cfg_path = os.path.join(ROOT, "config.json")
engine_path = os.path.join(ROOT, "engine", "stockfish.exe")
if os.path.isfile(cfg_path):
    engine_path = json.load(open(cfg_path, encoding="utf-8")).get("engine_path", engine_path)
engine = Stockfish(engine_path)
try:
    bad = chess.Board("rnbqkbnb/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b - - 0 1")
    raised = False
    try:
        engine.best_move(bad, 200)
    except chess.engine.EngineTerminatedError:
        raised = True
    except Exception as exc:                                  # noqa: BLE001
        check("抛出的是 EngineTerminatedError", False, f"{type(exc).__name__}: {exc}")
    check("不可能局面最终抛 EngineTerminatedError", raised)

    good = chess.Board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    try:
        move, _info = engine.best_move(good, 200)
        check("重启后仍能正常算棋", move is not None, str(move))
    except Exception as exc:                                  # noqa: BLE001
        check("重启后仍能正常算棋", False, f"{type(exc).__name__}: {exc}")
finally:
    engine.quit()

print()
if fails:
    for item in fails:
        print("FAIL:", item)
    print("\nENGINE GUARD PROBE FAIL")
    sys.exit(1)
print("ENGINE GUARD PROBE OK")
