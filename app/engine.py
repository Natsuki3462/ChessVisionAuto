"""Stockfish UCI wrapper."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import chess
import chess.engine

from common import CACHE_DIR, ROOT


def _use_project_temp() -> None:
    """Keep asyncio/Stockfish pipes off C: and avoid a broken TMP/TEMP env."""
    tmp = CACHE_DIR / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    path = str(tmp)
    tempfile.tempdir = path
    os.environ["TMP"] = path
    os.environ["TEMP"] = path


class Stockfish:
    def __init__(self, engine_path: str | Path, threads: int = 2, hash_mb: int = 64):
        self.path = Path(engine_path)
        if not self.path.is_absolute():
            # 配置里存相对路径，换台电脑也能用
            self.path = ROOT / self.path
        if not self.path.is_file():
            raise FileNotFoundError(
                f"找不到 Stockfish：{self.path}\n"
                "请先运行项目根目录的 download.bat 完成安装。")
        self.threads = threads
        self.hash_mb = hash_mb
        _use_project_temp()
        self._spawn()

    def _spawn(self) -> None:
        self.engine = chess.engine.SimpleEngine.popen_uci(str(self.path))
        try:
            self.engine.configure({"Threads": self.threads, "Hash": self.hash_mb})
        except chess.engine.EngineError:
            pass

    def restart(self) -> None:
        """Kill and re-spawn the engine process."""
        try:
            self.engine.quit()
        except Exception:                                  # noqa: BLE001
            pass
        _use_project_temp()
        self._spawn()

    def best_move(self, board: chess.Board, think_ms: int, retry: bool = True
                  ) -> tuple[chess.Move, dict]:
        seconds = max(0.001, think_ms / 1000.0)  # 0 ms means fastest possible search
        try:
            result = self.engine.play(board, chess.engine.Limit(time=seconds))
        except chess.engine.EngineTerminatedError:
            # Stockfish exits with code 1 when it refuses a position (e.g. material
            # that cannot exist). One restart + one retry separates "transient death"
            # from "this position is impossible" — the latter raises again and the
            # caller reports it in plain words.
            if not retry:
                raise
            self.restart()
            return self.best_move(board, think_ms, retry=False)
        if result.move is None:
            raise RuntimeError("engine returned no move")
        return result.move, result.info or {}

    def quit(self) -> None:
        try:
            self.engine.quit()
        except Exception:
            pass
