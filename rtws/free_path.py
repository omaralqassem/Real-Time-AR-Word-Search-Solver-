import random
import string
import time
from typing import Dict, List, Optional, Tuple

import cv2 as cv
import numpy as np

from .ARProjector import WORD_COLORS
from .arabic import put_text
from .search import DIRECTIONS, _is_low_confidence_cell
from .video import save_json


class TrieNode:
    __slots__ = ("children", "word")

    def __init__(self):
        self.children: Dict[str, "TrieNode"] = {}
        self.word: Optional[str] = None


def _build_trie(words: List[str]) -> TrieNode:
    root = TrieNode()
    for raw in words:
        w = raw.strip().upper()
        if not w:
            continue
        node = root
        for ch in w:
            if ch not in node.children:
                node.children[ch] = TrieNode()
            node = node.children[ch]
        node.word = w
    return root

def _dfs_exact(r: int, c: int,node: TrieNode,path: List[Tuple[int, int]],letter_grid: List[List[str]],rows: int,cols: int,visited: List[List[bool]],raw_paths: Dict[str, List[List[Tuple[int, int]]]],seen_keys: Dict[str, set],max_paths_per_word: int,):
    if node.word is not None:
        w = node.word
        if len(raw_paths[w]) < max_paths_per_word:
            pt_tup = tuple(path)
            key = min(pt_tup, pt_tup[::-1]) if w == w[::-1] else pt_tup
            if key not in seen_keys[w]:
                seen_keys[w].add(key)
                raw_paths[w].append(list(path))
    if not node.children:
        return
    for dr, dc, _ in DIRECTIONS:
        nr, nc = r + dr, c + dc
        if 0 <= nr < rows and 0 <= nc < cols and not visited[nr][nc]:
            nxt = node.children.get(letter_grid[nr][nc])
            if nxt is not None:
                visited[nr][nc] = True
                path.append((nr, nc))
                _dfs_exact(
                    nr,
                    nc,
                    nxt,
                    path,
                    letter_grid,
                    rows,
                    cols,
                    visited,
                    raw_paths,
                    seen_keys,
                    max_paths_per_word,
                )
                path.pop()
                visited[nr][nc] = False


def _dfs_tol(r: int,c: int,idx: int,path: List[Tuple[int, int]],subs: List[dict],score_sum: float,w: str,rows: int,cols: int,visited: List[List[bool]],candidates_grid: List[List[List[Tuple[str, float]]]],tol_matches: List[dict],tol_seen: set,allowed: int,max_paths_per_word: int,low_conf_thresh: float,low_margin_thresh: float,min_candidate_score: float,):
    if len(tol_matches) >= max_paths_per_word:
        return
    if idx == len(w) - 1:
        pt_tup = tuple(path)
        key = min(pt_tup, pt_tup[::-1]) if w == w[::-1] else pt_tup
        if key not in tol_seen:
            tol_seen.add(key)
            tol_matches.append({
                "word": w,
                "start": path[0],
                "end": path[-1],
                "direction": (0, 0),
                "dir_name": "FREE",
                "coords": list(path),
                "mismatches": len(subs),
                "status": "FOUND_WITH_DOUBT",
                "status_ar": "وُجدت مع شك",
                "substitutions": list(subs),
                "confidence": score_sum / len(w),
            })
        return

    target_ch = w[idx + 1]
    for dr, dc, _ in DIRECTIONS:
        nr, nc = r + dr, c + dc
        if 0 <= nr < rows and 0 <= nc < cols and not visited[nr][nc]:
            cands = candidates_grid[nr][nc]
            if cands[0][0] == target_ch:
                visited[nr][nc] = True
                path.append((nr, nc))
                _dfs_tol( nr,nc,idx + 1,path,subs,score_sum + cands[0][1],w,rows,cols,visited,candidates_grid,tol_matches,tol_seen,allowed,max_paths_per_word,low_conf_thresh,low_margin_thresh,min_candidate_score,)
                path.pop()
                visited[nr][nc] = False
            elif len(subs) < allowed and _is_low_confidence_cell(cands, low_conf_thresh, low_margin_thresh):
                alt = next(
                    (
                        (rk + 1, ch, sc)
                        for rk, (ch, sc) in enumerate(cands[1:], 1)
                        if ch == target_ch and sc >= min_candidate_score
                    ),
                    None,
                )
                if alt is not None:
                    rk, ch, sc = alt
                    visited[nr][nc] = True
                    path.append((nr, nc))
                    subs.append({
                        "coord": (nr, nc),
                        "read_as": cands[0][0],
                        "corrected_to": ch,
                        "candidate_rank": rk,
                        "score": sc,
                    })
                    _dfs_tol(nr,nc,idx + 1,path,subs,score_sum + sc,w,rows,cols,visited,candidates_grid,tol_matches,tol_seen,allowed,max_paths_per_word,low_conf_thresh,low_margin_thresh,min_candidate_score,)
                    subs.pop()
                    path.pop()
                    visited[nr][nc] = False

def search_words_trie( letter_grid: List[List[str]], words: List[str],candidates_grid: List[List[List[Tuple[str, float]]]],max_paths_per_word: int = 50,max_substitutions: int = 1,low_conf_thresh: float = 0.88,low_margin_thresh: float = 0.08,min_candidate_score: float = 0.55,) -> Dict[str, List[dict]]:
    rows = len(letter_grid)
    cols = len(letter_grid[0]) if rows else 0
    clean_words = [w.strip().upper() for w in words if w.strip()]
    if not rows or not cols or not clean_words:
        return {}
    root = _build_trie(clean_words)
    visited = [[False] * cols for _ in range(rows)]
    raw_paths: Dict[str, List[List[Tuple[int, int]]]] = {w: [] for w in clean_words}
    seen_keys: Dict[str, set] = {w: set() for w in clean_words}
    for r in range(rows):
        for c in range(cols):
            nxt = root.children.get(letter_grid[r][c])
            if nxt is not None:
                visited[r][c] = True
                _dfs_exact(r,c,nxt,[(r, c)],letter_grid,rows,cols,visited,raw_paths,seen_keys,max_paths_per_word,)
                visited[r][c] = False
    results: Dict[str, List[dict]] = {}
    missing_words: List[str] = []
    for w in clean_words:
        paths = raw_paths[w]
        if paths:
            matches = []
            for p in paths:
                conf = sum(candidates_grid[rr][cc][0][1] for rr, cc in p) / len(p)
                matches.append({
                    "word": w,
                    "start": p[0],
                    "end": p[-1],
                    "direction": (0, 0),
                    "dir_name": "FREE",
                    "coords": p,
                    "mismatches": 0,
                    "status": "EXACT",
                    "status_ar": "وُجدت بدقة",
                    "substitutions": [],
                    "confidence": conf,
                })
            matches.sort(key=lambda m: -m["confidence"])
            results[w] = matches
        else:
            missing_words.append(w)

    if max_substitutions > 0 and missing_words:
        for w in missing_words:
            if len(w) < 3:
                continue
            allowed = min(max_substitutions, max(1, len(w) // 4))
            tol_matches, tol_seen = [], set()

            for r in range(rows):
                for c in range(cols):
                    cands = candidates_grid[r][c]
                    if cands[0][0] == w[0]:
                        visited[r][c] = True
                        _dfs_tol(r,c,0,[(r, c)],[],cands[0][1],w,rows,cols,visited,candidates_grid,tol_matches,tol_seen,allowed,max_paths_per_word,low_conf_thresh,low_margin_thresh,min_candidate_score,)
                        visited[r][c] = False
                    elif _is_low_confidence_cell(cands, low_conf_thresh, low_margin_thresh):
                        alt = next(
                            (
                                (rk + 1, ch, sc)
                                for rk, (ch, sc) in enumerate(cands[1:], 1)
                                if ch == w[0] and sc >= min_candidate_score
                            ),
                            None,
                        )
                        if alt is not None:
                            rk, ch, sc = alt
                            visited[r][c] = True
                            _dfs_tol(r,c,0,[(r, c)],[{"coord": (r, c), "read_as": cands[0][0], "corrected_to": ch, "candidate_rank": rk, "score": sc}],sc,w,rows,cols,visited, candidates_grid,tol_matches,tol_seen,allowed,max_paths_per_word,low_conf_thresh,low_margin_thresh,min_candidate_score,)
                            visited[r][c] = False

            if tol_matches:
                tol_matches.sort(key=lambda m: (m["mismatches"], -m["confidence"]))
                min_s = tol_matches[0]["mismatches"]
                results[w] = [m for m in tol_matches if m["mismatches"] == min_s]

    return results
#getting the center of the cell depends on the x,y 
def _cell_center(r: int, c: int, cell_size: int) -> Tuple[int, int]:
    return (int((c + 0.5) * cell_size), int((r + 0.5) * cell_size))

# draw a filled circular badge with a white border and centered label
def _draw_badge(canvas, alpha, pt: Tuple[int, int], text: str, fill_color, cell_size: int):
    rad = max(7, int(cell_size * 0.22))
    cv.circle(canvas, pt, rad, fill_color, -1, cv.LINE_AA)
    cv.circle(canvas, pt, rad, (255, 255, 255), 1, cv.LINE_AA)
    cv.circle(alpha, pt, rad, 255, -1, cv.LINE_AA)
    scale = max(0.32, cell_size * 0.0085)
    (tw, th), _ = cv.getTextSize(text, cv.FONT_HERSHEY_SIMPLEX, scale, 1)
    tx, ty = pt[0] - tw // 2, pt[1] + th // 2
    cv.putText(canvas, text, (tx, ty), cv.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv.LINE_AA)
    cv.putText(alpha, text, (tx, ty), cv.FONT_HERSHEY_SIMPLEX, scale, 255, 1, cv.LINE_AA)


def build_freepath_overlay(rows: int,cols: int,cell_size: int,found_dict: Dict[str, List[dict]],occ_mask: Optional[np.ndarray],alt_idx: int = 0,):
    h, w = rows * cell_size, cols * cell_size
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    alpha = np.zeros((h, w), dtype=np.uint8)
    thick = max(8, int(cell_size * 0.38))
    #pick one candidate path per word 
    for idx, (word, matches) in enumerate(found_dict.items()):
        color = WORD_COLORS[idx % len(WORD_COLORS)]
        chosen_idx = alt_idx % len(matches)
        m = matches[chosen_idx]
        #split the path into visible segments to avoid drawing over occluded cells
        segs, cur = [], []
        for step_i, (r, c) in enumerate(m["coords"], start=1):
            if occ_mask is not None and occ_mask[r, c]:
                if cur:
                    segs.append(cur)
                    cur = []
            else:
                cur.append((step_i, r, c))
        if cur:
            segs.append(cur)
        #draw polyline path, rounded joint circles, and a direction arrow before the final letter
        for seg in segs:
            pts = [_cell_center(r, c, cell_size) for _, r, c in seg]
            if len(pts) >= 2:
                poly = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
                cv.polylines(canvas, [poly], False, color, thick, cv.LINE_AA)
                cv.polylines(alpha, [poly], False, 255, thick, cv.LINE_AA)
            for pt in pts:
                cv.circle(canvas, pt, thick // 2, color, -1, cv.LINE_AA)
                cv.circle(alpha, pt, thick // 2, 255, -1, cv.LINE_AA)

            if len(pts) >= 2 and seg[-1][0] == len(m["coords"]):
                p_prev, p_last = pts[-2], pts[-1]
                p_end = (int(p_prev[0] + 0.65 * (p_last[0] - p_prev[0])),
                         int(p_prev[1] + 0.65 * (p_last[1] - p_prev[1])))
                cv.arrowedLine(canvas, p_prev, p_end, (255, 255, 255), max(2, thick // 5), cv.LINE_AA, tipLength=0.45)
                cv.arrowedLine(alpha, p_prev, p_end, 255, max(2, thick // 5), cv.LINE_AA, tipLength=0.45)
        #draw start ("1") and end badges, plus the word label with match index and doubt "(?)" flag
        if segs:
            if segs[0][0][0] == 1:
                _draw_badge(canvas, alpha, _cell_center(segs[0][0][1], segs[0][0][2], cell_size), "1", (140, 45, 15), cell_size)
            last_step, lr, lc = segs[-1][-1]
            if last_step == len(m["coords"]):
                _draw_badge(canvas, alpha, _cell_center(lr, lc, cell_size), str(last_step), (140, 45, 15), cell_size)

            _, sr, sc = segs[0][0]
            lx = int((sc + 0.15) * cell_size)
            ly = max(14, int((sr + 0.22) * cell_size))
            alt_tag = f" ({chosen_idx + 1}/{len(matches)})" if len(matches) > 1 else ""
            doubt_tag = " (?)" if m["mismatches"] else ""
            tag = f"{word}{alt_tag}{doubt_tag}"
            put_text(canvas, tag, (lx, ly), 0.46, color, 2)
            put_text(alpha, tag, (lx, ly), 0.46, 255, 2)

    return canvas, alpha


def benchmark_b2_16x16(trials: int = 50, results_path: str = "./res/b2_benchmark_results.json"):
    random.seed(42)
    rows, cols = 16, 16
    words = ["COMPUTER", "VISION", "MATRIX", "OPTICAL", "CAMERA", "TRACKER", "HOMOGRAPHY", "PYRAMID", "CONTOUR", "FILTER"]
    grid = [[random.choice(string.ascii_uppercase) for _ in range(cols)] for _ in range(rows)]
    for (r, c), ch in zip([(1, 2), (1, 3), (2, 4), (3, 4), (4, 3), (4, 2)], "CAMERA"):
        grid[r][c] = ch
    cands = [[[(grid[r][c], 0.95), ("X", 0.50), ("Y", 0.40)] for c in range(cols)] for r in range(rows)]

    times_ms = []
    res = {}
    for _ in range(trials):
        t0 = time.perf_counter()
        res = search_words_trie(grid, words, cands)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    summary = {
        "grid_size": "16x16",
        "num_words": len(words),
        "trials": trials,
        "median_ms": round(float(np.median(times_ms)), 3),
        "max_ms": round(float(np.max(times_ms)), 3),
        "within_33ms_frame": bool(np.median(times_ms) < 33.3),
        "camera_paths_found": len(res.get("CAMERA", [])),
    }
    save_json(summary, results_path)
    print(summary)
    return summary


if __name__ == "__main__":
    benchmark_b2_16x16()