"""Auto-play controller: Stockfish decides our side, waits for the opponent when needed."""
from __future__ import annotations

import time

import chess
import chess.engine
from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot

from common import get_logger
from engine import Stockfish
from geometry import board_to_labels_grid, labels_grid_to_board
from locate import recognizer_validator, refine_screen_roi
from mouse import click_square, click_square_msg, stop_pressed
from recognizer import BoardRecognizer
from screen import grab, save_debug


def _detect_orientation(grid: list[list[str]]) -> str:
    """Infer view direction from top/bottom back-rank pieces.

    white_bottom: screen top = black's back rank, screen bottom = white's.
    black_bottom: the reverse. Kings/rooks usually stay on those ranks even
    mid-game, so this works beyond the opening too.
    """
    def count(row: int) -> tuple[int, int]:
        w = b = 0
        for cell in grid[row]:
            if cell == ".":
                continue
            if cell.isupper():
                w += 1
            else:
                b += 1
        return w, b

    tw, tb = count(0)
    bw, bb = count(7)
    white_bottom_score = tb + bw
    black_bottom_score = tw + bb
    if white_bottom_score == black_bottom_score == 0:
        return "white_bottom"
    return "white_bottom" if white_bottom_score > black_bottom_score else "black_bottom"


_START_FEN = chess.Board().board_fen()


def _infer_start_turn(board: chess.Board, our_side: chess.Color) -> chess.Color:
    """Whose move is it, judged from the position alone.

    The screen shows a static position, so the only safe inference is the one
    case that is unambiguous: the initial position means **White** moves first.
    Assuming "it is my turn" there is what made a black-side run play Black
    before the opponent had moved at all.
    """
    if board.board_fen() == _START_FEN:
        return chess.WHITE
    return our_side


def _infer_castling(board: chess.Board) -> None:
    """Conservatively set castling rights only when king and rook are on home squares."""
    rights = []
    checks = [
        (chess.E1, chess.H1, chess.Piece(chess.KING, chess.WHITE), chess.Piece(chess.ROOK, chess.WHITE), "K"),
        (chess.E1, chess.A1, chess.Piece(chess.KING, chess.WHITE), chess.Piece(chess.ROOK, chess.WHITE), "Q"),
        (chess.E8, chess.H8, chess.Piece(chess.KING, chess.BLACK), chess.Piece(chess.ROOK, chess.BLACK), "k"),
        (chess.E8, chess.A8, chess.Piece(chess.KING, chess.BLACK), chess.Piece(chess.ROOK, chess.BLACK), "q"),
    ]
    for ksq, rsq, kpiece, rpiece, flag in checks:
        if board.piece_at(ksq) == kpiece and board.piece_at(rsq) == rpiece:
            rights.append(flag)
    board.set_castling_fen("".join(rights) or "-")


# 每种棋子的「初始上限」；多出来的只能是升变来的，而升变要消耗兵。
_PIECE_LIMITS = {
    chess.PAWN: 8, chess.KNIGHT: 2, chess.BISHOP: 2,
    chess.ROOK: 2, chess.QUEEN: 1,
}


def _material_problem(board: chess.Board) -> str | None:
    """Describe why this position cannot exist, or ``None`` when it is plausible.

    Stockfish **refuses** such positions and exits with code 1
    (``CRITICAL ERROR: Unsupported position. Too many pieces for BLACK.``), which
    surfaces as ``EngineTerminatedError``. Reading a board off the screen can easily
    produce one — a knight misread as a bishop is enough.
    """
    for color in (chess.WHITE, chess.BLACK):
        side = "白方" if color == chess.WHITE else "黑方"
        pawns = len(board.pieces(chess.PAWN, color))
        if pawns > 8:
            return f"{side}有 {pawns} 个兵（最多 8 个）"
        total = sum(len(board.pieces(kind, color)) for kind in _PIECE_LIMITS)
        if board.king(color) is not None:
            total += 1
        if total > 16:
            return f"{side}有 {total} 个棋子（最多 16 个）"
        extra = sum(max(0, len(board.pieces(kind, color)) - limit)
                    for kind, limit in _PIECE_LIMITS.items() if kind != chess.PAWN)
        if extra > 8 - pawns:
            return (f"{side}多出 {extra} 个棋子（象/马/车/后），"
                    f"但只剩 {8 - pawns} 个兵可用于升变")
    return None


def _grid_diff(a: list[list[str]], b: list[list[str]], conf=None,
               threshold: float = 0.0) -> int:
    """Number of differing cells, skipping cells the recogniser is unsure about."""
    total = 0
    for r in range(8):
        for c in range(8):
            if conf is not None and conf[r][c] < threshold:
                continue
            if a[r][c] != b[r][c]:
                total += 1
    return total


def _match_move(board: chess.Board, grid: list[list[str]], conf, orientation: str,
                threshold: float = 0.62, max_diff: int = 2
                ) -> tuple[chess.Move | None, int]:
    """Best legal move by cell differences, with low-confidence cells ignored.

    Exact FEN matching means one misread square (a highlight, a mid-animation
    frame, a flickering empty square) makes the opponent's move invisible forever
    — that is the "偶发识别不到对手落子" symptom.

    Loosening the threshold alone would be dangerous: an unchanged board is only
    two cells away from *every* quiet move, so two stray misreads would fake a
    move. So a candidate must explain the picture **better than "nothing
    happened"** — ``wrong < wrong_if_unchanged`` — which is exactly what a real
    move does.
    """
    current = board_to_labels_grid(board, orientation)
    unchanged = _grid_diff(current, grid, conf, threshold)
    if unchanged == 0:
        return None, 0

    best: tuple[int, chess.Move] | None = None
    for move in board.legal_moves:
        copy = board.copy(stack=False)
        copy.push(move)
        after = board_to_labels_grid(copy, orientation)
        wrong = _grid_diff(after, grid, conf, threshold)
        if best is None or wrong < best[0]:
            best = (wrong, move)
    if best is None:
        return None, unchanged
    if best[0] >= unchanged or best[0] > max_diff:
        return None, best[0]
    return best[1], best[0]


def _moves_to_fen(board: chess.Board, target_fen: str) -> list[chess.Move]:
    """Find legal moves whose resulting piece placement matches target_fen."""
    found = []
    for move in board.legal_moves:
        copy = board.copy(stack=False)
        copy.push(move)
        if copy.board_fen() == target_fen:
            found.append(move)
    return found


class AutoPlayWorker(QObject):
    log = pyqtSignal(str)
    status = pyqtSignal(str)
    board_view = pyqtSignal(object, object)
    error = pyqtSignal(str)
    low_confidence = pyqtSignal(int)   # 低置信格数量；由界面决定是否继续
    finished = pyqtSignal()

    def __init__(self, cfg: dict, profile_dir: str, roi: dict, tuning: dict | None = None):
        super().__init__()
        self.cfg = cfg
        self.profile_dir = profile_dir
        self.roi = roi
        # 界面上的「AI 思考时间 / 等待超时 / 轮询间隔 / 落子延迟」通过这个共享字典
        # 实时生效。cfg 是启动时的快照，改它不会传进来。
        self.tuning = tuning if tuning is not None else {}
        self._stop = False
        self.logger = get_logger()

    def _tune(self, key: str, default):
        """Live value if the window has one, else the startup snapshot."""
        value = self.tuning.get(key)
        return self.cfg.get(key, default) if value is None else value

    @pyqtSlot()
    def stop(self) -> None:
        self._stop = True

    def _say(self, msg: str) -> None:
        self.logger.info(msg)
        self.log.emit(msg)

    def _refine_roi(self) -> dict:
        """Snap the configured frame onto the board before the first screenshot."""
        validator = None
        try:
            validator = recognizer_validator(
                BoardRecognizer(self.profile_dir),
                float(self.cfg.get("confidence_threshold", 0.62)),
            )
        except Exception:
            validator = None
        try:
            found, score, rough = refine_screen_roi(
                self.roi, float(self.cfg.get("refine_pad", 0.30)),
                float(self.cfg.get("refine_min_score", 25)),
                validator,
                exclude=self.cfg.get("own_window_rect"),
            )
        except Exception as exc:
            self._say(f"棋盘框精修跳过：{exc}")
            return self.roi
        if not found:
            if score >= float(self.cfg.get("refine_min_score", 25)):
                self._say(f"棋盘框精修：检测到的棋盘不可用（不在框定范围内或落在本软件窗口里，"
                          f"棋盘分 {score:.0f}），沿用原框")
            else:
                self._say(f"棋盘框精修：未检测到棋盘（棋盘分 {score:.0f}），沿用原框")
            return self.roi
        if found == self.roi:
            self._say(f"棋盘框已确认：{self.roi}（棋盘分 {score:.0f}）")
            return self.roi
        self._say(f"棋盘框已精修：{self.roi} → {found}（棋盘分 {score:.0f}，原框 {rough:.0f}）")
        return found

    @pyqtSlot()
    def run(self) -> None:
        engine: Stockfish | None = None
        try:
            rec = BoardRecognizer(self.profile_dir)
            orientation = rec.orientation
            self._say(f"加载样式：{self.profile_dir}，方向：{orientation}")
            engine = Stockfish(self.cfg["engine_path"])
            self._say("Stockfish 已启动")

            board = chess.Board()
            delay = int(self._tune("move_delay_ms", 500)) / 1000.0
            select_delay = int(self._tune("select_delay_ms", 500)) / 1000.0
            mode = self.cfg.get("control_mode", "cursor")
            internal = mode == "internal"
            verify = bool(self.cfg.get("verification", True)) and not internal
            max_fail = int(self.cfg.get("max_failures", 2))
            play_mode = self.cfg.get("play_mode", "self_only")
            self_only = play_mode == "self_only" and not internal
            side_cfg = self.cfg.get("our_side", "auto")
            start_mode = self.cfg.get("start_mode", "auto")
            orientation_cfg = self.cfg.get("orientation", "auto")
            start_turn_cfg = self.cfg.get("start_turn", "auto")
            threshold = float(self.cfg.get("confidence_threshold", 0.62))
            auto_start = start_mode == "auto" and not internal
            poll = max(10, int(self._tune("opponent_poll_ms", 400))) / 1000.0
            timeout = max(1000, int(self._tune("opponent_wait_timeout_ms", 60000))) / 1000.0
            clicker = None if internal else (click_square_msg if mode == "message" else click_square)
            self._say(f"落子方式：{mode}" + ("（不操作外部程序）" if internal else ""))
            self._say(f"对弈模式：{play_mode}")
            self._say(f"AI 思考时间：{int(self._tune('think_ms', 500))} ms"
                      f"（对局中可随时调整，下一手起生效）")

            if not internal and bool(self.cfg.get("auto_refine_on_start", True)):
                self.roi = self._refine_roi()

            our_side = chess.WHITE
            if auto_start:
                img = grab(self.roi)
                grid, conf = rec.recognize(img, self.roi)
                orientation = (orientation_cfg if orientation_cfg in ("white_bottom", "black_bottom")
                               else _detect_orientation(grid))
                if side_cfg in ("white", "black"):
                    our_side = chess.WHITE if side_cfg == "white" else chess.BLACK
                else:
                    our_side = chess.WHITE if orientation == "white_bottom" else chess.BLACK
                board = labels_grid_to_board(grid, orientation)
                _infer_castling(board)
                problem = _material_problem(board)
                if problem:
                    save_debug(img, "impossible_position.png")
                    self.error.emit(
                        f"从画面读出的局面不可能存在：{problem}。\n"
                        "Stockfish 会拒绝这种局面并直接退出，所以先停在这里。\n"
                        "多半是个别棋子识别错了：请点「自动识别」看低置信格，"
                        "或用「用当前画面标定」重标一次。"
                    )
                    self.finished.emit()
                    return
                if start_turn_cfg == "auto":
                    board.turn = _infer_start_turn(board, our_side)
                    if board.turn != our_side:
                        self._say(f"开局局面，白方先走；我方执"
                                  f"{'白' if our_side else '黑'}，等对手落子")
                    elif board.board_fen() != _START_FEN and our_side == chess.BLACK:
                        self._say("非开局局面，按「轮到我方」处理；"
                                  "若实际该白方走，请把「起始轮到」改成「白方先走」")
                else:
                    board.turn = chess.WHITE if start_turn_cfg == "white" else chess.BLACK
                low = sum(1 for row in conf for v in row if v < threshold)
                self._say(f"从当前画面载入局面：{board.board_fen()}，轮到{'白' if board.turn else '黑'}方，低置信格 {low}")
                self.board_view.emit(grid, conf)
                if low > 8:
                    save_debug(img, "low_confidence_start.png")
                    if not bool(self.cfg.get("allow_low_confidence", False)):
                        # Let the window offer "continue anyway"; it re-runs with the
                        # flag set instead of asking the user from this thread.
                        self.low_confidence.emit(low)
                        self.finished.emit()
                        return
                    self._say(f"低置信模式：{low}/64 格低置信，仍继续（每次落子后仍会回读校验画面）")
                if not board.is_valid():
                    self.error.emit(
                        f"从画面读取的局面不合法（{board.status()}），已停止。\n"
                        "请重新框定棋盘，确认 ROI 正好覆盖 8×8 棋盘。"
                    )
                    self.finished.emit()
                    return
            elif verify:
                img = grab(self.roi)
                grid, conf = rec.recognize(img, self.roi)
                if self_only:
                    orientation = _detect_orientation(grid)
                    our_side = chess.WHITE if orientation == "white_bottom" else chess.BLACK
                    if side_cfg in ("white", "black"):
                        our_side = chess.WHITE if side_cfg == "white" else chess.BLACK
                    self._say(f"视角 {orientation}，我方执{'白' if our_side else '黑'}")
                detected = labels_grid_to_board(grid, orientation)
                if detected.board_fen() != board.board_fen():
                    save_debug(img, "initial_mismatch.png")
                    self.error.emit("初始画面与标准开局不一致，已停止。请确认棋盘已摆成开局且 ROI 正确。")
                    self.finished.emit()
                    return
            elif self_only:
                our_side = chess.WHITE if side_cfg == "white" else chess.BLACK

            failures = 0
            ply = 0
            while not self._stop and not board.is_game_over():
                if stop_pressed():
                    self._say("检测到急停键，停止")
                    break

                # Wait for the opponent to move before touching our side.
                if self_only and board.turn != our_side:
                    waited = 0.0
                    stable = 0
                    pending: chess.Move | None = None
                    while not self._stop and board.turn != our_side:
                        if stop_pressed():
                            self._say("检测到急停键，停止")
                            break
                        poll = max(10, int(self._tune("opponent_poll_ms", 400))) / 1000.0
                        timeout = max(1000, int(self._tune("opponent_wait_timeout_ms", 60000))) / 1000.0
                        if waited >= timeout:
                            self.error.emit(f"等待对手落子超过 {int(timeout)} 秒，已暂停。")
                            self.finished.emit()
                            return
                        img = grab(self.roi)
                        grid, conf = rec.recognize(img, self.roi)
                        detected_fen = labels_grid_to_board(grid, orientation).board_fen()
                        if detected_fen == board.board_fen():
                            stable = 0
                            pending = None
                        else:
                            matches = _moves_to_fen(board, detected_fen)
                            if matches:
                                mv, diff = matches[0], 0
                            else:
                                mv, diff = _match_move(board, grid, conf, orientation, threshold)
                            if mv is not None:
                                # 同一着法连续两次才算数；两次读到不同候选就重来，
                                # 免得两帧不同的误读凑成一次假走子。
                                stable = stable + 1 if mv == pending else 1
                                pending = mv
                                if stable >= 2:
                                    san = board.san(mv)
                                    board.push(mv)
                                    self.board_view.emit(grid, conf)
                                    if diff:
                                        self._say(f"检测到对手着法 {mv.uci()} {san}"
                                                  f"（识别有 {diff} 格偏差，已按最接近的合法着法处理）")
                                    else:
                                        self._say(f"检测到对手着法 {mv.uci()} {san}")
                                    self.status.emit(f"对手 {san} ({mv.uci()})，轮到我方")
                                    stable = 0
                                    pending = None
                                    break
                            else:
                                stable = 0
                                pending = None
                        time.sleep(poll)
                        waited += poll
                    if self._stop or board.is_game_over():
                        break
                    if board.turn != our_side:
                        continue

                problem = _material_problem(board)
                if problem:
                    self.error.emit(f"局面不可能存在：{problem}。已停止，避免引擎崩溃。")
                    self.finished.emit()
                    return
                think_ms = int(self._tune("think_ms", 500))
                delay = int(self._tune("move_delay_ms", 500)) / 1000.0
                select_delay = int(self._tune("select_delay_ms", 500)) / 1000.0
                move, info = engine.best_move(board, think_ms)
                san = board.san(move)
                score = info.get("score")
                score_txt = ""
                if score is not None:
                    try:
                        score_txt = f" 评分 {score.pov(board.turn).cp / 100:.2f}"
                    except Exception:
                        score_txt = f" 评分 {score}"
                self.status.emit(f"第 {ply + 1} 手 | {'白' if board.turn else '黑'}方 | {san} ({move.uci()}){score_txt}")
                self._say(f"走子 {move.uci()} {san}")

                if clicker is not None:
                    clicker(move.from_square, self.roi, orientation)
                    if select_delay > 0:
                        time.sleep(select_delay)
                    clicker(move.to_square, self.roi, orientation)
                if move.promotion:
                    self._say(f"升变发生，默认选择 {chess.piece_symbol(move.promotion).upper()}（若软件弹出选择框请手动确认）")
                board.push(move)
                ply += 1
                time.sleep(delay)

                if internal:
                    self.board_view.emit(board_to_labels_grid(board, orientation), None)
                elif verify:
                    img = grab(self.roi)
                    grid, conf = rec.recognize(img, self.roi)
                    detected = labels_grid_to_board(grid, orientation)
                    self.board_view.emit(grid, conf)
                    # 同样按格子差异判断：1~2 格抖动（高亮/动画/擦线格）不该判失败。
                    expected = board_to_labels_grid(board, orientation)
                    diff = _grid_diff(expected, grid, conf, threshold)
                    if diff > 2:
                        handled = False
                        if self_only:
                            matches = _moves_to_fen(board, detected.board_fen())
                            if matches:
                                mv = matches[0]
                            else:
                                mv, _diff = _match_move(board, grid, conf, orientation, threshold)
                            if mv is not None:
                                opp_san = board.san(mv)
                                board.push(mv)
                                self._say(f"对手已快速回应 {mv.uci()} {opp_san}")
                                self.status.emit(f"对手 {opp_san} ({mv.uci()})，轮到我方")
                                handled = True
                        if not handled:
                            failures += 1
                            save_debug(img, f"mismatch_{ply:03d}.png")
                            self.error.emit(
                                f"第 {ply} 手后画面与预期不一致（第 {failures} 次），已暂停自动走子。\n"
                                f"预期：{board.board_fen()}\n画面：{detected.board_fen()}"
                            )
                            if failures >= max_fail:
                                self._say("连续失败达到上限，停止")
                                break
                    else:
                        if diff:
                            self._say(f"回读校验：{diff} 格与预期不同（按抖动处理，继续）")
                        failures = 0

            result = board.result() if board.is_game_over() else "用户停止"
            self._say(f"对局结束：{result}")
            self.status.emit(f"结束：{result}")
        except chess.engine.EngineTerminatedError:
            msg = ("Stockfish 进程退出了（它拒绝当前局面或自身崩溃）。\n"
                   "已尝试自动重启一次仍失败：请检查棋盘框/样式是否读出了不可能的局面"
                   "（比如同一方 9 个兵、3 个象）。")
            self.logger.exception(msg)
            self.error.emit(msg)
        except Exception as exc:  # noqa: BLE001
            msg = f"运行异常：{type(exc).__name__}: {exc}"
            self.logger.exception(msg)
            self.error.emit(msg)
        finally:
            if engine is not None:
                engine.quit()
            self.finished.emit()
