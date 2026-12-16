import os
import threading
import time
import cv2 as cv
import numpy as np

from .video import VideoSource, show_text_window
from .search import (
    load_words_from_file,
    generate_letter_templates,
    solve_grid,
    format_solution_report,
    save_low_confidence_report,
)
from .tracker import GridTracker, STATE_COLORS

WORD_COLORS = [
    (0, 220, 0),
    (255, 180, 0),
    (0, 165, 255),
    (255, 0, 200),
    (0, 255, 255),
    (255, 100, 100),
]


class SearchWorker:
    def __init__(self, templates, words, max_mismatches=2, try_rotations=True, use_secondary_features=True):
        self.templates = templates
        self.words = words
        self.max_mismatches = max_mismatches
        self.try_rotations = try_rotations
        self.use_secondary_features = use_secondary_features

        self._lock = threading.Lock()
        self._event = threading.Event()
        self._stop = False
        self._job = None
        self.solution = None
        self.t_solve_ms = 0.0
        self.solve_history_ms = []
        self._last_rot_idx = None
        self._busy = False

        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def submit(self, warped, rows, cols, force=False):
        with self._lock:
            if self._busy and not force:
                return False
            self._job = (warped.copy(), rows, cols)
            self._busy = True
            self._event.set()
            return True

    def get_latest(self):
        with self._lock:
            return self.solution, self.t_solve_ms

    def clear(self):
        with self._lock:
            self.solution = None
            self.t_solve_ms = 0.0
            self._last_rot_idx = None

    def stop(self):
        self._stop = True
        self._event.set()
        self._thread.join(timeout=1.0)

    def _loop(self):
        while not self._stop:
            self._event.wait(timeout=0.1)
            self._event.clear()
            if self._stop:
                break
            with self._lock:
                job, self._job, use_sec = self._job, None, self.use_secondary_features
            if job is None:
                continue

            warped, rows, cols = job
            t0 = time.perf_counter()
            sol = solve_grid(
                warped, rows, cols, self.words, self.templates,
                self.max_mismatches, self.try_rotations, self._last_rot_idx, use_sec
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                self.solution = sol
                self.t_solve_ms = dt_ms
                self.solve_history_ms.append(dt_ms)
                if sol is not None:
                    self._last_rot_idx = sol["rot_idx"]
                self._busy = False


class ARProjector:
    """Caches warped-grid highlight layer and projects onto live frames via Inverse Homography."""

    def __init__(self, ema_alpha=0.55):
        self.ema_alpha = ema_alpha
        self.smooth_corners = None
        self._cache_key = None
        self._canvas = None
        self._alpha = None

    def reset(self):
        self.smooth_corners = None
        self._cache_key = None
        self._canvas = None
        self._alpha = None

    def smooth_pose(self, raw_corners, rows, cols, cell_size):
        pts = np.asarray(raw_corners, dtype=np.float32).reshape(4, 2)
        if self.smooth_corners is None or np.max(np.linalg.norm(pts - self.smooth_corners, axis=1)) > 45.0:
            self.smooth_corners = pts.copy()
        else:
            self.smooth_corners = self.ema_alpha * pts + (1.0 - self.ema_alpha) * self.smooth_corners

        w, h = cols * cell_size, rows * cell_size
        dst_sq = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        H_inv = cv.getPerspectiveTransform(dst_sq, self.smooth_corners)

        # Corner reprojection error (projected corners vs raw tracked corners)
        proj = cv.perspectiveTransform(dst_sq.reshape(-1, 1, 2), H_inv).reshape(4, 2)
        corner_err = float(np.mean(np.linalg.norm(proj - pts, axis=1)))
        return self.smooth_corners, H_inv, corner_err

    def _build_warped_layer(self, rows, cols, cell_size, found_dict, occ_mask):
        h, w = rows * cell_size, cols * cell_size
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        alpha = np.zeros((h, w), dtype=np.uint8)
        thick = max(8, int(cell_size * 0.42))

        for idx, (word, matches) in enumerate(found_dict.items()):
            color = WORD_COLORS[idx % len(WORD_COLORS)]
            for occ_idx, m in enumerate(matches, start=1):
                segs, cur = [], []
                for r, c in m["coords"]:
                    if occ_mask is not None and occ_mask[r, c]:
                        if cur:
                            segs.append(cur)
                            cur = []
                    else:
                        cur.append((r, c))
                if cur:
                    segs.append(cur)

                for seg in segs:
                    p1 = (int((seg[0][1] + 0.5) * cell_size), int((seg[0][0] + 0.5) * cell_size))
                    p2 = (int((seg[-1][1] + 0.5) * cell_size), int((seg[-1][0] + 0.5) * cell_size))
                    cv.line(canvas, p1, p2, color, thick, cv.LINE_AA)
                    cv.line(alpha, p1, p2, 255, thick, cv.LINE_AA)

                if segs:
                    lx = int((segs[0][0][1] + 0.2) * cell_size)
                    ly = max(14, int((segs[0][0][0] + 0.25) * cell_size))
                    tag = f"{word}{' #' + str(occ_idx) if len(matches) > 1 else ''}{' (?)' if m['mismatches'] else ''}"
                    cv.putText(canvas, tag, (lx, ly), cv.FONT_HERSHEY_SIMPLEX, 0.48, color, 2, cv.LINE_AA)
                    cv.putText(alpha, tag, (lx, ly), cv.FONT_HERSHEY_SIMPLEX, 0.48, 255, 2, cv.LINE_AA)

        return canvas, alpha

    def project(self, frame, res, found_dict):
        if not found_dict:
            return frame, 0.0

        rows, cols, cell_size = res["rows"], res["cols"], res["cell_size"]
        occ_mask = res["occluded_mask"]
        _, H_inv, corner_err = self.smooth_pose(res["corners"], rows, cols, cell_size)

        occ_key = occ_mask.tobytes() if occ_mask is not None else b""
        key = (id(found_dict), rows, cols, cell_size, occ_key)
        if key != self._cache_key:
            self._canvas, self._alpha = self._build_warped_layer(rows, cols, cell_size, found_dict, occ_mask)
            self._cache_key = key

        fh, fw = frame.shape[:2]
        proj_bgr = cv.warpPerspective(self._canvas, H_inv, (fw, fh), flags=cv.INTER_LINEAR)
        proj_alpha = cv.warpPerspective(self._alpha, H_inv, (fw, fh), flags=cv.INTER_LINEAR)

        a = (proj_alpha.astype(np.float32) / 255.0)[..., None] * 0.48
        blended = frame.astype(np.float32) * (1.0 - a) + proj_bgr.astype(np.float32) * a
        return np.clip(blended, 0, 255).astype(np.uint8), corner_err


def draw_status_bar(frame, words, found_dict, state, fps, med_fps, corner_err, debug=False, paused=False):
    h, w = frame.shape[:2]
    bar_h = 68
    overlay = frame.copy()
    cv.rectangle(overlay, (0, 0), (w, bar_h), (20, 24, 32), -1)
    frame = cv.addWeighted(overlay, 0.78, frame, 0.22, 0)

    # Top row: FPS, State badge, Corner reprojection error, Mode flags
    st_col = STATE_COLORS.get(state, (255, 255, 255))
    fps_col = (0, 255, 0) if (not paused and med_fps >= 15.0) else (0, 80, 255)
    cv.putText(frame, f"FPS: {fps:.1f} (Med {med_fps:.1f})", (14, 24), cv.FONT_HERSHEY_SIMPLEX, 0.62, fps_col, 2, cv.LINE_AA)
    cv.putText(frame, f"STATE: {state}{'[PAUSED]' if paused else ''}", (240, 24), cv.FONT_HERSHEY_SIMPLEX, 0.62, st_col, 2, cv.LINE_AA)
    cv.putText(frame, f"ProjErr: {corner_err:.2f}px | Debug(d): {'ON' if debug else 'OFF'} | Reset(r)", (510, 24),
               cv.FONT_HERSHEY_SIMPLEX, 0.54, (200, 210, 220), 1, cv.LINE_AA)

    # Bottom row: Found words in their exact highlight colors, missing words in muted red-gray
    found_keys = list(found_dict.keys()) if found_dict else []
    color_map = {word: WORD_COLORS[idx % len(WORD_COLORS)] for idx, word in enumerate(found_keys)}

    x = 14
    for word in words:
        if word in color_map:
            col = color_map[word]
            doubt = "?" if found_dict[word][0]["mismatches"] > 0 else ""
            label = f"[{word}{doubt}]"
        else:
            col = (120, 120, 150)
            label = word
        cv.putText(frame, label, (x, 54), cv.FONT_HERSHEY_SIMPLEX, 0.56, col, 2, cv.LINE_AA)
        x += cv.getTextSize(label, cv.FONT_HERSHEY_SIMPLEX, 0.56, 2)[0][0] + 14
        if x > w - 80:
            break

    return frame


def run_pipeline(source=0, words_file="words.txt", mirror=False, width=1280, height=720, snapshot_dir="snapshots"):
    words = load_words_from_file(words_file) if os.path.exists(words_file) else ["PYTHON", "VISION", "OPENCV", "MATRIX", "LEVEL"]
    video = VideoSource(source, width=width, height=height)
    templates = generate_letter_templates(size=24)
    tracker = GridTracker()
    projector = ARProjector()
    worker = SearchWorker(templates, words)
    os.makedirs(snapshot_dir, exist_ok=True)

    paused = debug = False
    frame = res = last_warp = last_printed = None
    snap_cnt = rep_cnt = 0
    prev_t = time.perf_counter()
    fps = med_fps = t_cap = t_trk = corner_err = 0.0
    fps_hist, err_hist = [], []

    try:
        while True:
            if not paused or frame is None:
                t0 = time.perf_counter()
                ret, frame = video.read()
                t_cap = (time.perf_counter() - t0) * 1000.0
                if not ret or frame is None:
                    break
                if mirror:
                    frame = cv.flip(frame, 1)

                now = time.perf_counter()
                if now > prev_t:
                    fps = 1.0 / (now - prev_t)
                    fps_hist.append(fps)
                    med_fps = float(np.median(fps_hist))
                prev_t = now

                t0 = time.perf_counter()
                res = tracker.update(frame, templates, worker.use_secondary_features)
                t_trk = (time.perf_counter() - t0) * 1000.0

                if res["solve_warp"] is not None:
                    last_warp = res["solve_warp"]
                    worker.submit(last_warp, res["rows"], res["cols"], force=True)
                elif res["state"] == "SEARCH":
                    worker.clear()
                    projector.reset()
                    last_warp = last_printed = None

            sol, t_sol = worker.get_latest()
            if sol is not None:
                sig = tuple(sorted(sol["found"].keys()))
                if sig and sig != last_printed:
                    print(format_solution_report(sol, words))
                    last_printed = sig

            vis = frame.copy()
            found = bool(res and res["found"])
            st = res["state"] if res else "SEARCH"
            st_col = STATE_COLORS[st]
            corner_err = 0.0

            if found:
                smooth_quad, _, corner_err = projector.smooth_pose(res["corners"], res["rows"], res["cols"], res["cell_size"])
                err_hist.append(corner_err)
                cv.polylines(vis, [np.int32(smooth_quad)], True, st_col, 2, cv.LINE_AA)
                if sol:
                    vis, corner_err = projector.project(vis, res, sol["found"])

                if debug and res["cell_map"]:
                    occ = res["occluded_mask"]
                    for (r, c), cell in res["cell_map"].items():
                        pt = tuple(np.int32(np.round(cell["image_center"])))
                        cv.circle(vis, pt, 3, (0, 140, 255) if (occ is not None and occ[r, c]) else (0, 0, 255), -1)

            vis = draw_status_bar(vis, words, sol["found"] if sol else None, st, fps, med_fps, corner_err, debug, paused)
            cv.imshow("AR Word Search Solver", vis)

            if debug:
                if found and res["warped"] is not None:
                    cv.imshow("Warped Grid", res["warped"])
                show_text_window([
                    f"State: {st} | FullDet%: {res['full_detect_pct'] if res else 100:.1f}% | CornerProjErr: {corner_err:.2f}px",
                    f"Time (ms) -> Cap: {t_cap:.1f} | Track(T4): {t_trk:.1f} | Solve(T3): {t_sol:.1f}",
                    f"Grid: {res['rows']}x{res['cols'] if found else 'N/A'} | Tilt: {res['tilt_deg'] if res else 0:.1f} deg | Occ: {(res['occluded_ratio']*100) if res else 0:.1f}%",
                    "Keys: d(Debug) r(Reset) p(Pause) f(SecFeat) g(Print) e(5-Card) s(Snap) q/Esc(Quit)",
                ], window_name="Pipeline Status")

            key = cv.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            elif key in (ord("d"), ord("D")):
                debug = not debug
                if not debug:
                    for win in ("Warped Grid", "Pipeline Status"):
                        try:
                            cv.destroyWindow(win)
                        except cv.error:
                            pass
            elif key in (ord("p"), ord("P"), ord(" ")):
                paused = not paused
                prev_t = time.perf_counter()
            elif key in (ord("r"), ord("R")):
                tracker.reset()
                projector.reset()
                worker.clear()
                last_warp = last_printed = None
            elif key in (ord("f"), ord("F")):
                worker.use_secondary_features = not worker.use_secondary_features
                if last_warp is not None:
                    worker.submit(last_warp, res["rows"], res["cols"], force=True)
            elif key in (ord("g"), ord("G")) and sol:
                print(format_solution_report(sol, words))
            elif key in (ord("e"), ord("E")) and sol:
                rep_cnt += 1
                save_low_confidence_report(sol, top_n=5, output_path=os.path.join(snapshot_dir, f"low_conf_{rep_cnt:02d}.png"))
            elif key in (ord("s"), ord("S")):
                snap_cnt += 1
                cv.imwrite(os.path.join(snapshot_dir, f"ar_snapshot_{snap_cnt:02d}.png"), vis)
    finally:
        worker.stop()
        video.release()
        cv.destroyAllWindows()
        if fps_hist:
            mean_err = float(np.mean(err_hist)) if err_hist else 0.0
            print(f"\nMedian FPS: {np.median(fps_hist):.2f} | FullDet%: {100.0 * tracker.full_detect_frames / max(tracker.total_frames, 1):.2f}% | CornerProjErr: {mean_err:.2f}px")