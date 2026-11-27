"""Locate the exact 8x8 board rectangle inside a rough, user-drawn region.

The user only has to frame "somewhere around the board". This module finds the
precise square and returns ``None`` when the region does not contain a board, so
a bad guess can never silently break recognition.

Two independent signals are combined:

* **alternation** — a real board alternates two colours, so neighbouring squares
  differ a lot while squares of the same parity differ very little. Each square
  is sampled at its four *corners* (median per channel), which stays correct when
  pieces cover the middle of the square.
* **border** — the pattern must stop at the frame's edge. This is what separates
  the true board from a window shifted by a whole square, which the alternation
  term alone scores identically.

The square size and grid phase come from the transition profile of the region
(9 evenly spaced boundaries), which is far cheaper and more exact than a brute
force search.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

MIN_SCORE = 25.0
CONFIDENT_SCORE = 150.0  # a real board scores far above this; skip the wide pass
CORNER_FRAC = 0.16       # side of a corner patch, relative to one square
CORNER_INSET = 0.14      # distance from the square's corner to the patch
MIN_SIDE = 48            # a board smaller than this is not worth detecting
MAX_SEARCH_SIDE = 880    # search on a downscaled copy for speed

_Q = 16                  # pixels per square after normalisation
_S = 8 * _Q


def _clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))


def _corner_colors(arr: np.ndarray, x: float, y: float, w: float, h: float) -> np.ndarray:
    """8x8x3 matrix of per-square background colours (median of four corners).

    The rectangle is resampled to a fixed 8*_Q grid and box-filtered, so the four
    corner patches become four array lookups instead of 256 tiny slices.
    """
    height, width = arr.shape[:2]
    x0 = int(_clamp(int(round(x)), 0, width - 2))
    y0 = int(_clamp(int(round(y)), 0, height - 2))
    x1 = int(_clamp(int(round(x + w)), x0 + 2, width))
    y1 = int(_clamp(int(round(y + h)), y0 + 2, height))
    crop = np.ascontiguousarray(arr[y0:y1, x0:x1])
    if crop.shape[0] < 2 or crop.shape[1] < 2:
        return np.zeros((8, 8, 3), np.float32)
    small = cv2.resize(crop, (_S, _S), interpolation=cv2.INTER_AREA)
    patch = max(3, int(_Q * CORNER_FRAC) | 1)
    blurred = cv2.blur(small, (patch, patch))

    off = int(round((CORNER_INSET + CORNER_FRAC / 2.0) * _Q))
    lo = np.arange(8) * _Q + off
    hi = np.arange(8) * _Q + _Q - off
    corners = [
        blurred[np.ix_(lo, lo)],
        blurred[np.ix_(lo, hi)],
        blurred[np.ix_(hi, lo)],
        blurred[np.ix_(hi, hi)],
    ]
    return np.median(np.stack(corners), axis=0)


def _alternation(cells: np.ndarray) -> float:
    adj = np.concatenate([
        np.linalg.norm(cells[:, 1:] - cells[:, :-1], axis=2).ravel(),
        np.linalg.norm(cells[1:] - cells[:-1], axis=2).ravel(),
    ])
    same = np.concatenate([
        np.linalg.norm(cells[:, 2:] - cells[:, :-2], axis=2).ravel(),
        np.linalg.norm(cells[2:] - cells[:-2], axis=2).ravel(),
    ])
    return float(np.median(adj) - np.median(same))


def _border(arr: np.ndarray, rect: dict, cells: np.ndarray) -> float:
    """How strongly the checker pattern stops at the rectangle's border."""
    x, y, w, h = rect["x"], rect["y"], rect["w"], rect["h"]
    height, width = arr.shape[:2]
    parity = (np.mgrid[0:8, 0:8].sum(axis=0)) % 2
    c0 = np.median(cells[parity == 0].reshape(-1, 3), axis=0)
    c1 = np.median(cells[parity == 1].reshape(-1, 3), axis=0)
    expected = (c0 + c1) / 2.0

    sw = max(2, int(w / 8.0 * 0.25))
    sh = max(2, int(h / 8.0 * 0.25))
    x0, x1 = int(x), int(x + w)
    y0, y1 = int(y), int(y + h)
    diffs: list[float] = []
    if x0 - sw >= 0:
        diffs.append(float(np.linalg.norm(
            np.median(arr[y0:y1, x0 - sw:x0].reshape(-1, 3), axis=0) - expected)))
    if x1 + sw <= width:
        diffs.append(float(np.linalg.norm(
            np.median(arr[y0:y1, x1:x1 + sw].reshape(-1, 3), axis=0) - expected)))
    if y0 - sh >= 0:
        diffs.append(float(np.linalg.norm(
            np.median(arr[y0 - sh:y0, x0:x1].reshape(-1, 3), axis=0) - expected)))
    if y1 + sh <= height:
        diffs.append(float(np.linalg.norm(
            np.median(arr[y1:y1 + sh, x0:x1].reshape(-1, 3), axis=0) - expected)))
    return min(diffs) if diffs else 0.0


def _evaluate(arr: np.ndarray, rect: dict) -> tuple[float, float]:
    """Return ``(board_score, border_score)`` with a single corner sampling."""
    if rect["w"] < MIN_SIDE or rect["h"] < MIN_SIDE:
        return -1e9, 0.0
    if rect["x"] < -1 or rect["y"] < -1:
        return -1e9, 0.0
    if rect["x"] + rect["w"] > arr.shape[1] + 1 or rect["y"] + rect["h"] > arr.shape[0] + 1:
        return -1e9, 0.0
    cells = _corner_colors(arr, rect["x"], rect["y"], rect["w"], rect["h"])
    return _alternation(cells), _border(arr, rect, cells)


def board_score(arr: np.ndarray, rect: dict) -> float:
    """How much the rectangle looks like an 8x8 chessboard (higher is better)."""
    return _evaluate(arr, rect)[0]


def rank_score(arr: np.ndarray, rect: dict) -> float:
    """Board-likeness plus border evidence; used to choose between candidates."""
    score, border = _evaluate(arr, rect)
    return score + border


def _square(rect: dict) -> dict:
    """Force a candidate into a centred square."""
    side = (rect["w"] + rect["h"]) / 2.0
    return {
        "x": rect["x"] + rect["w"] / 2.0 - side / 2.0,
        "y": rect["y"] + rect["h"] / 2.0 - side / 2.0,
        "w": side,
        "h": side,
    }


def _snap_to_colors(arr: np.ndarray, rect: dict, tol_ratio: float = 0.30) -> dict | None:
    """Snap the rectangle onto the exact extent of the board's two square colours."""
    cells = _corner_colors(arr, rect["x"], rect["y"], rect["w"], rect["h"])
    parity = (np.mgrid[0:8, 0:8].sum(axis=0)) % 2
    c0 = np.median(cells[parity == 0].reshape(-1, 3), axis=0)
    c1 = np.median(cells[parity == 1].reshape(-1, 3), axis=0)
    sep = float(np.linalg.norm(c0 - c1))
    if sep < 12.0:
        return None
    tol = max(12.0, sep * tol_ratio)

    height, width = arr.shape[:2]
    pad = int(rect["w"] * 0.35)
    x0 = _clamp(int(rect["x"]) - pad, 0, width - 1)
    y0 = _clamp(int(rect["y"]) - pad, 0, height - 1)
    x1 = _clamp(int(rect["x"] + rect["w"]) + pad, x0 + 1, width)
    y1 = _clamp(int(rect["y"] + rect["h"]) + pad, y0 + 1, height)
    region = arr[y0:y1, x0:x1]

    dist = np.minimum(
        np.linalg.norm(region - c0, axis=2),
        np.linalg.norm(region - c1, axis=2),
    )
    mask = (dist < tol).astype(np.uint8)
    ksz = max(3, int(rect["w"] / 26.0) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((ksz, ksz), np.uint8))

    cx = int(_clamp(rect["x"] + rect["w"] / 2.0 - x0, 0, mask.shape[1] - 1))
    cy = int(_clamp(rect["y"] + rect["h"] / 2.0 - y0, 0, mask.shape[0] - 1))
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    label = int(labels[cy, cx])
    if label == 0:
        return None
    bx, by, bw, bh, area = (int(v) for v in stats[label])
    if area < 0.05 * region.shape[0] * region.shape[1]:
        return None
    if bw < MIN_SIDE or bh < MIN_SIDE:
        return None
    return _square({
        "x": float(bx + x0), "y": float(by + y0),
        "w": float(bw), "h": float(bh),
    })


def _hill_climb(arr: np.ndarray, rect: dict, rounds: int = 7,
                step_ratio: float = 0.08) -> tuple[dict, float]:
    """Coordinate ascent on (centre x, centre y, side) with a shrinking step."""
    height, width = arr.shape[:2]
    cx = rect["x"] + rect["w"] / 2.0
    cy = rect["y"] + rect["h"] / 2.0
    side = (rect["w"] + rect["h"]) / 2.0

    def score_at(ncx: float, ncy: float, ns: float) -> float:
        if ns < MIN_SIDE:
            return -1e9
        # The frame must stay fully inside the image: a clipped candidate gets
        # scored on a different crop than the one it claims to describe.
        if ncx - ns / 2 < 0 or ncy - ns / 2 < 0:
            return -1e9
        if ncx + ns / 2 > width or ncy + ns / 2 > height:
            return -1e9
        return board_score(arr, {"x": ncx - ns / 2, "y": ncy - ns / 2, "w": ns, "h": ns})

    best = score_at(cx, cy, side)
    step = side * step_ratio
    for _ in range(rounds):
        moved = True
        guard = 0
        while moved and guard < 40:
            moved = False
            guard += 1
            for dcx, dcy, ds in (
                (step, 0, 0), (-step, 0, 0), (0, step, 0), (0, -step, 0),
                (0, 0, step), (0, 0, -step),
            ):
                ncx, ncy, ns = cx + dcx, cy + dcy, side + ds
                s = score_at(ncx, ncy, ns)
                if s > best + 1e-6:
                    best, cx, cy, side = s, ncx, ncy, ns
                    moved = True
                    break
        step *= 0.5
    return {
        "x": int(round(cx - side / 2.0)),
        "y": int(round(cy - side / 2.0)),
        "w": int(round(side)),
        "h": int(round(side)),
    }, best


def _multi_start(arr: np.ndarray, rect: dict) -> tuple[dict, float]:
    """Try small offsets and side lengths before climbing, to dodge half-square traps."""
    side = (rect["w"] + rect["h"]) / 2.0
    cx = rect["x"] + rect["w"] / 2.0
    cy = rect["y"] + rect["h"] / 2.0
    best_rect, best_score = rect, board_score(arr, rect)
    for ds in (0.92, 1.0, 1.08):
        for ox in (-0.10, 0.0, 0.10):
            for oy in (-0.10, 0.0, 0.10):
                ns = side * ds
                cand = {
                    "x": cx + ox * side - ns / 2.0,
                    "y": cy + oy * side - ns / 2.0,
                    "w": ns, "h": ns,
                }
                s = board_score(arr, cand)
                if s > best_score:
                    best_score, best_rect = s, cand
    return best_rect, best_score


def _iou(a: dict, b: dict) -> float:
    ax1, ay1 = a["x"] + a["w"], a["y"] + a["h"]
    bx1, by1 = b["x"] + b["w"], b["y"] + b["h"]
    ix = max(0.0, min(ax1, bx1) - max(a["x"], b["x"]))
    iy = max(0.0, min(ay1, by1) - max(a["y"], b["y"]))
    inter = ix * iy
    union = a["w"] * a["h"] + b["w"] * b["h"] - inter
    return inter / union if union > 0 else 0.0


def _center_inside(rect: dict, box: dict) -> bool:
    cx = rect["x"] + rect["w"] / 2.0
    cy = rect["y"] + rect["h"] / 2.0
    return box["x"] <= cx <= box["x"] + box["w"] and box["y"] <= cy <= box["y"] + box["h"]


def _transition_profiles(arr: np.ndarray, region: dict):
    """Per-column / per-row mean colour jump inside the region."""
    x0 = int(_clamp(region["x"], 0, arr.shape[1] - 2))
    y0 = int(_clamp(region["y"], 0, arr.shape[0] - 2))
    x1 = int(_clamp(region["x"] + region["w"], x0 + 2, arr.shape[1]))
    y1 = int(_clamp(region["y"] + region["h"], y0 + 2, arr.shape[0]))
    sub = arr[y0:y1, x0:x1]
    dx = np.abs(np.diff(sub, axis=1)).mean(axis=(0, 2))
    dy = np.abs(np.diff(sub, axis=0)).mean(axis=(1, 2))
    return dx, dy, x0, y0


def _period_candidates(profile: np.ndarray, max_periods: int = 3, keep: int = 3):
    """Square size + grid placements from a 1D transition profile.

    A board has 9 evenly spaced boundaries, so a correct ``(side, placement)`` pair
    puts all nine samples on jumps and all eight midpoints on flat colour. That
    contrast — mean(boundary) − mean(midpoint) — is what is scored here.

    Two details matter and both were bugs before:

    * **Every placement is scored on its own.** Summing the nine samples for the
      best phase and then ranking *sides* by that sum lets a single huge spike
      (a window edge, 3x the board's jumps) outvote the board's nine real edges.
    * **Boundaries are sampled with a 1-pixel neighbourhood.** Anti-aliased edges
      are 1-2 px wide, so an integer sample can miss the peak entirely.

    Placements that differ by a whole square score identically on the profile, so
    several are kept per side; the caller's border evidence picks the real one.
    """
    n = len(profile)
    if n < 24:
        return []
    peak = profile.copy()
    peak[1:-1] = np.maximum(np.maximum(profile[:-2], profile[1:-1]), profile[2:])

    min_s = max(10, int(n / 90))
    max_s = max(min_s + 1, int(n / 8))
    found: list[tuple[float, int, int]] = []
    for side in range(min_s, max_s + 1):
        span = 8 * side
        if span + 1 > n:
            break
        idx = np.arange(0, span + 1, side)
        mid = idx[:-1] + side // 2
        phases = np.arange(0, n - span)
        if phases.size == 0:
            continue
        boundary = peak[phases[:, None] + idx[None, :]].mean(axis=1)
        middle = profile[phases[:, None] + mid[None, :]].mean(axis=1)
        contrast = boundary - middle
        picked: list[int] = []
        for i in np.argsort(contrast)[::-1]:
            start = int(phases[i])
            if all(abs(start - other) >= 0.6 * side for other in picked):
                picked.append(start)
            if len(picked) >= keep:
                break
        for start in picked:
            found.append((float(contrast[np.searchsorted(phases, start)]), side, start))
    found.sort(key=lambda t: t[0], reverse=True)

    out: list[tuple[int, int]] = []
    for _, side, start in found:
        # Near-identical grids (one pixel of side, half a square of phase) are the
        # same hypothesis; keep only the best of each cluster.
        if all(abs(side - s2) > max(2, 0.06 * side) or abs(start - p2) > 0.5 * side
               for s2, p2 in out):
            out.append((side, start))
        if len(out) >= max_periods * keep:
            break
    return out


def _grid_candidates(arr: np.ndarray, region: dict) -> list[dict]:
    """Board rectangles derived from the grid periodicity of the region."""
    dx, dy, ox, oy = _transition_profiles(arr, region)
    xs = _period_candidates(dx)
    ys = _period_candidates(dy)
    out: list[dict] = []
    for side_x, start_x in xs:
        for side_y, start_y in ys:
            rect = _square({
                "x": float(start_x + ox), "y": float(start_y + oy),
                "w": float(8 * side_x), "h": float(8 * side_y),
            })
            if rect["x"] < 0 or rect["y"] < 0:
                continue
            if rect["x"] + rect["w"] > arr.shape[1] + 1:
                continue
            if rect["y"] + rect["h"] > arr.shape[0] + 1:
                continue
            out.append(rect)
    return out


def _coarse_candidates(arr: np.ndarray, max_candidates: int = 4) -> list[dict]:
    """Board-sized squares guessed from pairs of dominant colours."""
    height, width = arr.shape[:2]
    step = max(1, int(round(max(width, height) / 260.0)))
    sub = arr[::step, ::step]
    sh, sw = sub.shape[:2]
    if sh < 12 or sw < 12:
        return []
    points = sub.reshape(-1, 3)
    k = int(_clamp(points.shape[0] // 800, 4, 8))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    try:
        _, labels, centers = cv2.kmeans(
            points.astype(np.float32), k, None, criteria, 3, cv2.KMEANS_PP_CENTERS
        )
    except cv2.error:
        return []
    labels = labels.ravel().reshape(sh, sw)
    counts = np.bincount(labels.ravel(), minlength=k)

    kernel_size = max(3, int(min(sh, sw) / 55.0) | 1)
    kernel = np.ones((kernel_size, kernel_size), np.uint8)

    found: dict[tuple[int, int, int, int], tuple[int, tuple[int, int, int, int]]] = {}
    for i in range(k):
        for j in range(i + 1, k):
            if counts[i] < points.shape[0] * 0.015 or counts[j] < points.shape[0] * 0.015:
                continue
            sep = float(np.linalg.norm(centers[i] - centers[j]))
            if sep < 16.0:
                continue
            mask = ((labels == i) | (labels == j)).astype(np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            num, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
            for idx in range(1, num):
                bx, by, bw, bh, area = (int(v) for v in stats[idx])
                if area < sh * sw * 0.02:
                    continue
                ratio = bw / max(bh, 1)
                if not (0.72 <= ratio <= 1.40):
                    continue
                if bw < 8 or bh < 8:
                    continue
                key = (bx // 4, by // 4, bw // 4, bh // 4)
                if area > found.get(key, (-1, None))[0]:
                    found[key] = (area, (bx, by, bw, bh))

    ranked = sorted(found.values(), key=lambda kv: kv[0], reverse=True)[:max_candidates]
    return [
        _square({"x": box[0] * step, "y": box[1] * step,
                 "w": box[2] * step, "h": box[3] * step})
        for _, box in ranked
    ]


def _scale_sweep(arr: np.ndarray, region: dict, max_evals: int = 260, keep: int = 4) -> list[dict]:
    """Last resort: sliding square window over a few scales."""
    height, width = arr.shape[:2]
    rx, ry = region["x"], region["y"]
    rw = min(region["w"], width - rx)
    rh = min(region["h"], height - ry)
    if rw < MIN_SIDE or rh < MIN_SIDE:
        return []

    scales = (0.16, 0.22, 0.30, 0.41, 0.55, 0.73, 0.97)
    per_scale = max(6, max_evals // len(scales))
    found: list[tuple[float, dict]] = []

    for factor in scales:
        side = min(rw, rh) * factor
        if side < MIN_SIDE:
            continue
        step = max(side * 0.5, 1.0)
        while True:
            nx = int((rw - side) / step) + 1
            ny = int((rh - side) / step) + 1
            if nx * ny <= per_scale or step >= side:
                break
            step *= 1.4
        for iy in range(max(1, ny)):
            for ix in range(max(1, nx)):
                rect = {"x": rx + ix * step, "y": ry + iy * step, "w": side, "h": side}
                if rect["x"] + side > width + 1 or rect["y"] + side > height + 1:
                    continue
                found.append((rank_score(arr, rect), rect))

    found.sort(key=lambda t: t[0], reverse=True)
    return [rect for _, rect in found[:keep]]


def _fit_grid(arr: np.ndarray, rect: dict, iterations: int = 3) -> dict | None:
    """Re-fit a candidate rectangle onto the exact square boundaries, sub-pixel.

    The search runs on a downscaled copy, so its square size is an *integer* — on a
    720 px board that quantises the side to 8 px, and the resulting crop is off by
    up to four pixels at the far edge. Recognition is sensitive to that (each cell
    ends up sampling a sliver of its neighbour), so the last step is done here, on
    the original pixels: locate all nine boundaries near where the candidate puts
    them, then least-squares fit ``position = start + k * side`` through them.

    The search window is 20 % of a square, which is wide enough for the integer
    side error but still strictly inside one square, so a boundary can never latch
    onto its neighbour.
    """
    height, width = arr.shape[:2]
    current = dict(rect)
    for _ in range(max(1, iterations)):
        side = (current["w"] + current["h"]) / 2.0
        if side < MIN_SIDE:
            return None
        square = side / 8.0
        reach = max(2, int(round(square * 0.20)))
        pad = int(square * 1.2) + 1
        x0 = _clamp(int(current["x"]) - pad, 0, width - 1)
        y0 = _clamp(int(current["y"]) - pad, 0, height - 1)
        x1 = _clamp(int(current["x"] + current["w"]) + pad, x0 + 2, width)
        y1 = _clamp(int(current["y"] + current["h"]) + pad, y0 + 2, height)
        sub = arr[y0:y1, x0:x1]
        if sub.shape[0] < 8 or sub.shape[1] < 8:
            return None
        profiles = (
            ("x", "w", np.abs(np.diff(sub, axis=1)).mean(axis=(0, 2)), x0, current["x"]),
            ("y", "h", np.abs(np.diff(sub, axis=0)).mean(axis=(1, 2)), y0, current["y"]),
        )
        fitted: dict[str, float] = {}
        for start_key, size_key, profile, origin, start in profiles:
            base = start - origin
            positions: list[float] = []
            weights: list[float] = []
            orders: list[float] = []
            for k in range(9):
                expected = base + k * square
                lo = max(0, int(round(expected)) - reach)
                hi = min(len(profile), int(round(expected)) + reach + 1)
                if hi - lo < 1:
                    continue
                segment = profile[lo:hi]
                index = int(np.argmax(segment))
                # Sub-pixel peak: the jump profile is a 1-2 px ramp, so the integer
                # argmax is half a pixel off on average. A parabola through the three
                # samples around the peak removes that quantisation.
                offset = 0.0
                if 0 < index < len(segment) - 1:
                    left, mid, right = (float(segment[index - 1]), float(segment[index]),
                                        float(segment[index + 1]))
                    denom = left - 2.0 * mid + right
                    if abs(denom) > 1e-9:
                        offset = float(np.clip(0.5 * (left - right) / denom, -1.0, 1.0))
                # ``profile[i]`` is the jump between pixels i and i+1, so a boundary
                # sitting exactly on column X shows up at index X-1. Without the +1
                # the whole fit lands a pixel up and to the left.
                positions.append(float(lo + index) + 1.0 + offset)
                weights.append(float(segment[index]))
                orders.append(float(k))
            if len(positions) < 5:
                return None
            pos = np.asarray(positions)
            w = np.asarray(weights)
            # Drop boundaries that found no real jump (they only add noise to the fit).
            keep = w >= 0.35 * w.max()
            if keep.sum() < 5:
                return None
            pos, w = pos[keep], w[keep]
            orders_arr = np.asarray(orders)[keep]
            w = w / w.sum()
            design = np.stack([np.ones_like(pos), orders_arr], axis=1)
            try:
                coef, *_ = np.linalg.lstsq(
                    design.T @ (w[:, None] * design), design.T @ (w * pos), rcond=None
                )
            except np.linalg.LinAlgError:
                return None
            intercept, step = float(coef[0]), float(coef[1])
            # A fit that is not close to the candidate's own period is garbage.
            if not (0.75 * square <= step <= 1.35 * square):
                return None
            fitted[start_key] = intercept + origin
            fitted[size_key] = 8.0 * step
        current = {
            "x": fitted["x"], "y": fitted["y"],
            "w": fitted["w"], "h": fitted["h"],
        }
    return _square(current)


def _snap_integer(arr: np.ndarray, rect: dict, validator, clean: float = 0.85) -> dict:
    """Pick the best whole-pixel rectangle around a sub-pixel fit.

    The least-squares fit is sub-pixel, so rounding can still leave the frame one
    pixel off in x, y or side — and at that point a couple of squares sit right on
    the confidence threshold. Every combination of the two nearest integers for
    x and y and the three nearest side lengths is tried, which covers the joint
    corrections a one-axis-at-a-time search would miss. Only strict improvements
    are accepted, so this can never make a good frame worse.

    A frame that already recognises cleanly (no square under the threshold) skips
    the search entirely, which keeps the common case at a single recogniser call.
    """
    xs = sorted({int(np.floor(rect["x"])), int(np.ceil(rect["x"]))})
    ys = sorted({int(np.floor(rect["y"])), int(np.ceil(rect["y"]))})
    base_side = int(round(rect["w"]))
    sides = [base_side - 1, base_side, base_side + 1]

    start = {"x": int(round(rect["x"])), "y": int(round(rect["y"])),
             "w": base_side, "h": base_side}
    best_val = _validate_candidate(arr, start, validator)
    if best_val is None or best_val >= clean:
        return start
    best = start
    for side in sides:
        if side < MIN_SIDE:
            continue
        for x in xs:
            for y in ys:
                cand = {"x": x, "y": y, "w": side, "h": side}
                if cand == start:
                    continue
                value = _validate_candidate(arr, cand, validator)
                if value is not None and value > best_val + 1e-9:
                    best, best_val = cand, value
    return best


def refine_board_rect(
    img: Image.Image,
    rough: dict | None = None,
    min_score: float = MIN_SCORE,
    validator=None,
) -> tuple[dict | None, float, float]:
    """Find the exact board square inside ``rough``.

    Returns ``(rect, score, rough_score)``. ``rect`` is in ``img`` coordinates and
    is ``None`` when nothing board-like was found. ``rough_score`` is the score of
    the region as given, so callers can decide whether refining actually helped.

    ``validator`` (see :func:`recognizer_validator`) is a **gate**, not a judge: it
    only decides whether the refined frame is genuinely better than the frame it
    was given. When it is not, ``None`` is returned so the caller keeps its own
    frame untouched. Ranking candidates by the recogniser does not work — it is
    scale-blind (every crop is resized to 8x8), so it happily reports a frame
    shifted by one whole square as a perfectly recognised board.

    Two passes: the first trusts the user's frame (small padding). If that fails
    the frame probably cut the board, so the second pass searches a much wider
    area around it.
    """
    arr_full = np.asarray(img.convert("RGB"), np.float32)
    height, width = arr_full.shape[:2]
    if height < MIN_SIDE or width < MIN_SIDE:
        return None, -1e9, -1e9

    first_rough_score = -1e9
    best_rect: dict | None = None
    best_score = -1e9
    for pass_index, pad_ratio in enumerate((0.08, None) if rough else (0.0,)):
        rect, score, rough_score = _attempt(arr_full, rough, pad_ratio)
        if pass_index == 0:
            first_rough_score = rough_score
        if rect is not None and score > best_score:
            best_rect, best_score = rect, score
        if best_score >= CONFIDENT_SCORE:
            break
    if best_rect is None or best_score < min_score:
        return None, best_score, first_rough_score

    # The search runs on a downscaled copy, so its square size is an integer; the
    # fitted grid is what makes the frame land on the real boundaries. It is taken
    # unconditionally — rank_score *prefers* a frame a couple of pixels inside the
    # board, so using it to veto the fit would keep exactly the error we are fixing.
    fitted = _fit_grid(arr_full, best_rect)
    if fitted is not None:
        best_rect = fitted
    best_rect = _square(best_rect)
    if validator is not None:
        # Snap **before** rounding: the fit is sub-pixel, and once it has been
        # rounded to an int the ±1 candidate on the discarded side is gone — which
        # is exactly the candidate that usually reads perfectly.
        best_rect = {k: float(v) for k, v in
                     _snap_integer(arr_full, best_rect, validator).items()}
    result = {
        "x": int(round(best_rect["x"])),
        "y": int(round(best_rect["y"])),
        "w": max(MIN_SIDE, int(round(best_rect["w"]))),
        "h": max(MIN_SIDE, int(round(best_rect["h"]))),
    }

    if rough is not None:
        # A frame the user drew "roughly around the board" must end up on a board
        # that sits where they framed. Without this, a padded screen grab can lock
        # onto some other board-like widget (the app's own preview, a thumbnail)
        # and silently replace a perfectly good frame with the wrong one.
        covers_center = _center_inside(result, rough)
        if not covers_center and _iou(result, rough) < 0.30:
            return None, best_score, first_rough_score

    if validator is not None and rough is not None:
        # Only meaningful when a frame was handed in: without one there is nothing
        # to compare the result against (full-screen search passes ``rough=None``).
        given = _validate_candidate(arr_full, rough, validator)
        found = _validate_candidate(arr_full, result, validator)
        if given is not None and found is not None and given >= found:
            # The frame we were handed already reads at least as well; moving it
            # could only make recognition worse.
            return None, best_score, first_rough_score
    return result, best_score, first_rough_score


def align_frame(arr: np.ndarray, rect: dict, score_fn, reach: int = 3,
                size_span: int = 4, step: int = 1) -> tuple[dict, float | None]:
    """Nudge a frame by whole pixels until ``score_fn`` likes it best.

    The grid fit is only good to ~2 px, and that is not good enough for styles
    whose pieces sit on their own sub-pixel grid: measured on a 664 px board a 3 px
    size error turns 0 low-confidence squares into 11.

    Three sweeps, in the order that matters: position (a couple of pixels is the
    usual error, and a coarse step of 3 would skip right over the optimum), then
    side, then position again by one pixel.

    ``score_fn`` receives a cropped PIL image and returns a larger-is-better score
    (``recognizer.quick_score`` is the intended one).
    """
    start = {k: int(round(rect[k])) for k in ("x", "y", "w", "h")}
    height, width = arr.shape[:2]
    best = dict(start)
    best_val = _validate_candidate(arr, best, score_fn)
    if best_val is None:
        return start, None

    def consider(candidate: dict) -> None:
        nonlocal best, best_val
        side = candidate["w"]
        if side < MIN_SIDE or candidate["x"] < 0 or candidate["y"] < 0:
            return
        if candidate["x"] + side > width or candidate["y"] + side > height:
            return
        value = _validate_candidate(arr, candidate, score_fn)
        if value is not None and value > best_val + 1e-9:
            best, best_val = candidate, value

    def sweep_xy(span: int, stride: int = 1) -> None:
        base = dict(best)
        for dx in range(-span, span + 1, stride):
            for dy in range(-span, span + 1, stride):
                if dx == 0 and dy == 0:
                    continue
                consider({"x": base["x"] + dx, "y": base["y"] + dy,
                          "w": base["w"], "h": base["h"]})

    def sweep_size(span: int) -> None:
        base = dict(best)
        for ds in range(-span, span + 1):
            if ds == 0:
                continue
            consider({"x": base["x"], "y": base["y"],
                      "w": base["w"] + ds, "h": base["h"] + ds})

    sweep_xy(reach, max(1, step))
    sweep_size(size_span)
    sweep_xy(1)
    return best, best_val


def _clamp_rect(rect: dict, shape) -> dict:
    """Shift a rectangle back inside the image so it can still be scored."""
    height, width = shape[:2]
    side = min(rect["w"], width, height)
    x = min(max(rect["x"], 0.0), max(0.0, width - side))
    y = min(max(rect["y"], 0.0), max(0.0, height - side))
    return {"x": x, "y": y, "w": side, "h": side}


def recognizer_validator(recognizer, threshold: float = 0.62):
    """Turn a style recogniser into a candidate scorer.

    ``board_score`` is deliberately tolerant (corner medians), so it happily rates a
    frame a couple of percent too small *higher* than the correct one — while such a
    frame wrecks the actual cell-by-cell match. When a style profile exists, the only
    honest judge of a frame is "how well does this profile recognise it".
    """
    def validate(crop: Image.Image) -> float:
        _grid, conf = recognizer.recognize(crop)
        flat = [v for row in conf for v in row]
        low = sum(1 for v in flat if v < threshold)
        return -10.0 * low + sum(flat) / len(flat)

    return validate


def _validate_candidate(arr: np.ndarray, rect: dict, validator) -> float | None:
    x0 = int(max(0, round(rect["x"])))
    y0 = int(max(0, round(rect["y"])))
    x1 = int(min(arr.shape[1], round(rect["x"] + rect["w"])))
    y1 = int(min(arr.shape[0], round(rect["y"] + rect["h"])))
    if x1 - x0 < MIN_SIDE or y1 - y0 < MIN_SIDE:
        return None
    crop = Image.fromarray(arr[y0:y1, x0:x1].astype(np.uint8))
    try:
        return float(validator(crop))
    except Exception:
        return None


def _attempt(arr_full: np.ndarray, rough: dict | None, pad_ratio: float | None):
    height, width = arr_full.shape[:2]
    if rough and pad_ratio is not None:
        pad = int(pad_ratio * max(rough["w"], rough["h"]))
        x0 = _clamp(int(rough["x"]) - pad, 0, width - 1)
        y0 = _clamp(int(rough["y"]) - pad, 0, height - 1)
        x1 = _clamp(int(rough["x"] + rough["w"]) + pad, x0 + 1, width)
        y1 = _clamp(int(rough["y"] + rough["h"]) + pad, y0 + 1, height)
    else:
        x0, y0, x1, y1 = 0, 0, width, height

    crop = arr_full[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    scale = min(1.0, MAX_SEARCH_SIDE / float(max(ch, cw)))
    if scale < 1.0:
        small = Image.fromarray(crop.astype(np.uint8)).resize(
            (max(1, int(cw * scale)), max(1, int(ch * scale))), Image.Resampling.BILINEAR
        )
        arr = np.asarray(small, np.float32)
    else:
        arr = crop

    if rough:
        rough_local = _square({
            "x": (rough["x"] - x0) * scale,
            "y": (rough["y"] - y0) * scale,
            "w": rough["w"] * scale,
            "h": rough["h"] * scale,
        })
    else:
        rough_local = {"x": 0.0, "y": 0.0, "w": float(arr.shape[1]), "h": float(arr.shape[0])}
    rough_score = board_score(arr, _clamp_rect(rough_local, arr.shape))

    # Fast, exact path: periodicity gives the square size and the grid phase.
    candidates = [rough_local] + _grid_candidates(arr, rough_local)
    ranked = sorted(((rank_score(arr, c), board_score(arr, c), c) for c in candidates),
                    key=lambda t: t[0], reverse=True)
    best_rank, best_score, best_rect = ranked[0]

    if best_score < CONFIDENT_SCORE:
        # Fallback candidates only when the grid path was not convincing.
        extra = [c for c in _coarse_candidates(arr) if _iou(c, rough_local) > 0.05]
        if len(extra) < 2:
            extra.extend(_scale_sweep(arr, rough_local))
        for cand in extra:
            s, b = _evaluate(arr, cand)
            if s + b > best_rank:
                best_rank, best_score, best_rect = s + b, s, cand

    # Border evidence rejects whole-square shifts, so ranking candidates by
    # rank_score is what picks the region. A tiny polish then fixes the last few
    # pixels without letting the score drift a full square.
    polished, polished_score = _hill_climb(arr, best_rect, rounds=2, step_ratio=0.012)
    if rank_score(arr, polished) >= best_rank - 1e-6:
        best_rect, best_score = polished, polished_score

    if best_score < MIN_SCORE:
        for _, _, cand in ranked[:2]:
            seeded, _ = _multi_start(arr, cand)
            refined, refined_score = _hill_climb(arr, seeded)
            if refined_score > best_score:
                best_rect, best_score = refined, refined_score

    if best_score < MIN_SCORE:
        return None, best_score, rough_score

    inv = 1.0 / scale if scale > 0 else 1.0
    result = {
        "x": best_rect["x"] * inv + x0,
        "y": best_rect["y"] * inv + y0,
        "w": best_rect["w"] * inv,
        "h": best_rect["h"] * inv,
    }
    return result, best_score, rough_score


def refine_screen_roi(
    roi: dict,
    pad_ratio: float = 0.30,
    min_score: float = MIN_SCORE,
    validator=None,
    exclude: dict | None = None,
) -> tuple[dict | None, float, float]:
    """Grab the screen around ``roi`` and snap it onto the board inside.

    The grab is padded so a frame that is slightly too small can still be fixed.
    Returns ``(new_roi, score, rough_score)`` in screen coordinates.

    ``exclude`` is a screen rectangle the result must not land in — pass the app's
    own window there. This program draws a board preview of its own, and without
    the exclusion a padded grab happily snaps onto that preview instead of the
    game the user is actually playing.
    """
    from screen import grab, virtual_screen_rect

    vr = virtual_screen_rect()
    pad = int(pad_ratio * max(roi["w"], roi["h"]))
    x = max(vr["x"], int(roi["x"]) - pad)
    y = max(vr["y"], int(roi["y"]) - pad)
    x2 = min(vr["x"] + vr["w"], int(roi["x"] + roi["w"]) + pad)
    y2 = min(vr["y"] + vr["h"], int(roi["y"] + roi["h"]) + pad)
    if x2 - x < MIN_SIDE or y2 - y < MIN_SIDE:
        return None, -1e9, -1e9

    img = grab({"x": x, "y": y, "w": x2 - x, "h": y2 - y})
    rough = {
        "x": int(roi["x"]) - x, "y": int(roi["y"]) - y,
        "w": int(roi["w"]), "h": int(roi["h"]),
    }
    found, score, rough_score = refine_board_rect(img, rough, min_score, validator)
    if found is None:
        return None, score, rough_score
    result = {
        "x": found["x"] + x, "y": found["y"] + y,
        "w": found["w"], "h": found["h"],
    }
    if exclude is not None and _center_inside(result, exclude):
        # It locked onto something inside our own window — the board preview.
        return None, score, rough_score
    return result, score, rough_score


def snap_to_board_colors(img: Image.Image, rect: dict) -> dict | None:
    """Public wrapper: snap a nearly-correct rect onto the board's two square colours.

    Useful where no style profile exists yet (calibration): the tolerance of
    ``board_score`` can leave the frame a couple of percent too small, and that is
    exactly what makes a saved style slightly misaligned.
    """
    arr = np.asarray(img.convert("RGB"), np.float32)
    found = _snap_to_colors(arr, rect)
    if found is None:
        return None
    return {
        "x": int(round(found["x"])), "y": int(round(found["y"])),
        "w": int(round(found["w"])), "h": int(round(found["h"])),
    }
