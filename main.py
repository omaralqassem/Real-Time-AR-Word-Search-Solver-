import os
import threading
import time
import cv2 as cv
import numpy as np

from video import VideoSource, show_text_window
from grid import detect_grid
from search import (
    load_words_from_file,
    generate_letter_templates,
    solve_grid,
    format_solution_report,
    save_low_confidence_report,
)


WORD_COLORS = [
    (0, 220, 0),      # Green
    (255, 180, 0),    # Cyan-Blue
    (0, 165, 255),    # Orange
    (255, 0, 200),    # Magenta
    (0, 255, 255),    # Yellow
    (255, 100, 100),  # Light Blue
]


class SearchWorker:
    """Runs T3 solve_grid() in a background thread so the camera loop stays >15 FPS."""

    def __init__(
        self,
        templates,
        words,
        max_mismatches=2,
        try_rotations=True,
        use_secondary_features=True,
    ):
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
                job = self._job
                self._job = None
                use_sec = self.use_secondary_features

            if job is None:
                continue

            warped, rows, cols = job
            t0 = time.perf_counter()
            sol = solve_grid(
                warped,
                rows,
                cols,
                self.words,
                templates=self.templates,
                max_mismatches=self.max_mismatches,
                try_rotations=self.try_rotations,
                preferred_rot_idx=self._last_rot_idx,
                use_secondary_features=use_sec,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0

            with self._lock:
                self.solution = sol
                self.t_solve_ms = dt_ms
                self.solve_history_ms.append(dt_ms)
                if sol is not None:
                    self._last_rot_idx = sol["rot_idx"]
                self._busy = False


def draw_ar_solutions(frame, cell_map, found_dict):
    """Draw semi-transparent AR word highlights (including all repeated occurrences)."""
    if not cell_map or not found_dict:
        return frame

    overlay = frame.copy()
    for idx, (word, matches) in enumerate(found_dict.items()):
        color = WORD_COLORS[idx % len(WORD_COLORS)]
        for occ_idx, m in enumerate(matches, start=1):
            start_rc, end_rc = m["start"], m["end"]
            if start_rc not in cell_map or end_rc not in cell_map:
                continue

            x1, y1 = cell_map[start_rc]["image_center"]
            x2, y2 = cell_map[end_rc]["image_center"]
            pt1 = (int(round(x1)), int(round(y1)))
            pt2 = (int(round(x2)), int(round(y2)))

            thickness = 16 if m["mismatches"] == 0 else 10
            cv.line(overlay, pt1, pt2, color, thickness, cv.LINE_AA)

            suffix = f" #{occ_idx}" if len(matches) > 1 else ""
            doubt_tag = "" if m["mismatches"] == 0 else " (?)"
            label = f"{word}{suffix}{doubt_tag}"
            cv.putText(
                overlay,
                label,
                (pt1[0] - 10, pt1[1] - 10),
                cv.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv.LINE_AA,
            )

    return cv.addWeighted(overlay, 0.45, frame, 0.55, 0)


def draw_warped_solutions(warped, rows, cols, found_dict):
    """Draw all occurrences of found words on the top-down warped grid."""
    if warped is None or not found_dict or not rows or not cols:
        return warped

    overlay = warped.copy()
    h, w = warped.shape[:2]
    cell_h, cell_w = h / rows, w / cols

    for idx, (word, matches) in enumerate(found_dict.items()):
        color = WORD_COLORS[idx % len(WORD_COLORS)]
        for m in matches:
            r1, c1 = m["start"]
            r2, c2 = m["end"]
            pt1 = (int((c1 + 0.5) * cell_w), int((r1 + 0.5) * cell_h))
            pt2 = (int((c2 + 0.5) * cell_w), int((r2 + 0.5) * cell_h))
            cv.line(
                overlay,
                pt1,
                pt2,
                color,
                max(4, int(min(cell_h, cell_w) * 0.35)),
                cv.LINE_AA,
            )

    return cv.addWeighted(overlay, 0.45, warped, 0.55, 0)


def run_pipeline(
    source=0,
    words_file="words.txt",
    fallback_words=None,
    width=1280,
    height=720,
    scale=0.5,
    min_score=0.55,
    warp_size=600,
    cell_size=48,
    solve_interval_sec=0.35,
    max_mismatches=2,
    try_rotations=True,
    use_secondary_features=True,
    snapshot_dir="snapshots",
):
    if words_file and os.path.exists(words_file):
        words = load_words_from_file(words_file)
        print(f"Loaded {len(words)} words from {words_file}: {words}")
    else:
        words = fallback_words or ["PYTHON", "VISION", "OPENCV", "MATRIX", "LEVEL"]
        print(f"words_file '{words_file}' not found. Using fallback words: {words}")

    video = VideoSource(source, width=width, height=height)
    templates = generate_letter_templates(size=24)
    worker = SearchWorker(
        templates,
        words,
        max_mismatches=max_mismatches,
        try_rotations=try_rotations,
        use_secondary_features=use_secondary_features,
    )
    os.makedirs(snapshot_dir, exist_ok=True)

    paused = False
    frame = None
    res = None
    snapshot_count = 0
    report_count = 0

    prev_time = time.perf_counter()
    last_submit_time = 0.0
    last_printed_found = None

    fps = 0.0
    median_fps = 0.0
    t_capture = 0.0
    t_detect = 0.0
    fps_history = []
    capture_history = []
    detect_history = []

    try:
        while True:
            if not paused or frame is None:
                # 1. Read frame (T1)
                t0 = time.perf_counter()
                ret, frame = video.read()
                t_capture = (time.perf_counter() - t0) * 1000.0
                if not ret or frame is None:
                    break
                capture_history.append(t_capture)

                curr_time = time.perf_counter()
                dt = curr_time - prev_time
                prev_time = curr_time
                if dt > 0:
                    fps = 1.0 / dt
                    fps_history.append(fps)
                    median_fps = float(np.median(fps_history))

                # 2. Detect & warp grid (T2)
                t0 = time.perf_counter()
                res = detect_grid(
                    frame,
                    scale=scale,
                    min_score=min_score,
                    warp_size=warp_size,
                    cell_size=cell_size,
                )
                t_detect = (time.perf_counter() - t0) * 1000.0
                detect_history.append(t_detect)

                # 3. Non-blocking submit to T3 worker thread
                valid_grid = (
                    res is not None
                    and res["found"]
                    and res["warped"] is not None
                    and res["rows"]
                    and res["cols"]
                )
                if valid_grid:
                    now = time.perf_counter()
                    if (now - last_submit_time) >= solve_interval_sec:
                        if worker.submit(res["warped"], res["rows"], res["cols"]):
                            last_submit_time = now
                else:
                    worker.clear()

            solution, t_solve = worker.get_latest()

            # Auto-print full eval report when the found word set updates
            if solution is not None:
                found_sig = tuple(sorted(solution["found"].keys()))
                if found_sig and found_sig != last_printed_found:
                    print(format_solution_report(solution, words))
                    last_printed_found = found_sig

            # 4. Draw detection + AR overlay
            display_frame = frame.copy()
            rows_img, cols_img = frame.shape[:2]
            actual_res = f"{cols_img}x{rows_img}"
            found = bool(res and res["found"])

            if found:
                cv.polylines(
                    display_frame, [np.int32(res["corners"])], True, (0, 255, 0), 3
                )
                if res["cell_map"]:
                    for cell in res["cell_map"].values():
                        x, y = cell["image_center"]
                        cv.circle(
                            display_frame,
                            (int(round(x)), int(round(y))),
                            3,
                            (0, 0, 255),
                            -1,
                        )
                    if solution is not None:
                        display_frame = draw_ar_solutions(
                            display_frame, res["cell_map"], solution["found"]
                        )

                if res["warped"] is not None:
                    warped_vis = (
                        draw_warped_solutions(
                            res["warped"], res["rows"], res["cols"], solution["found"]
                        )
                        if solution is not None
                        else res["warped"]
                    )
                    cv.imshow("Warped Grid", warped_vis)

            # 5. Draw FPS & status text
            fps_ok = not paused and median_fps >= 15.0
            status_text = f"FPS: {fps:.1f} | Med: {median_fps:.1f} | {actual_res}"
            if paused:
                status_text += " [PAUSED]"
            cv.putText(
                display_frame,
                status_text,
                (15, 35),
                cv.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0) if fps_ok else (0, 0, 255),
                2,
                cv.LINE_AA,
            )
            cv.imshow("Live Grid Detection", display_frame)

            # 6. Metrics window
            grid_size = (
                f"{res['rows']}x{res['cols']}"
                if (found and res["rows"] and res["cols"])
                else "N/A"
            )
            score_val = res["score"] if found else 0.0
            state_str = "PAUSED" if paused else "LIVE"
            found_words = list(solution["found"].keys()) if solution else []
            missing_words = solution["missing"] if solution else words
            rot_deg = solution["rotation_deg"] if solution else 0
            mean_conf = solution["mean_confidence"] if solution else 0.0
            exact_cnt = (
                sum(1 for ms in solution["found"].values() if ms[0]["mismatches"] == 0)
                if solution
                else 0
            )
            doubt_cnt = len(found_words) - exact_cnt
            sec_feat_str = "ON" if worker.use_secondary_features else "OFF"

            show_text_window(
                [
                    f"FPS: {fps:.1f} | Median FPS: {median_fps:.1f} ({'PASS >=15' if median_fps >= 15 else 'LOW <15'}) | {actual_res} | {state_str}",
                    f"Latency (ms) -> Capture: {t_capture:.1f} | Grid(T2): {t_detect:.1f} | Search(T3 async): {t_solve:.1f}",
                    f"Grid Found: {found} | Score: {score_val:.2f} | Size: {grid_size} | Rot: {rot_deg} deg | SecFeat: {sec_feat_str}",
                    f"Words: {len(found_words)}/{len(words)} (Exact: {exact_cnt}, Doubt: {doubt_cnt}) | Mean Conf: {mean_conf:.2f}",
                    f"Found: {', '.join(found_words) or 'None'}",
                    f"Missing: {', '.join(missing_words) or 'None'}",
                    "Controls: p(Pause) r(Re-solve) f(SecFeat) g(Print) e(5-Card Report) s(Snap) q/Esc(Exit)",
                ],
                window_name="Pipeline Status",
            )

            # 7. Keyboard controls
            key = cv.waitKey(1) & 0xFF
            if key == 27 or key in (ord("q"), ord("Q")):
                break
            elif key in (ord("p"), ord("P"), ord(" ")):
                paused = not paused
                prev_time = time.perf_counter()
            elif key in (ord("r"), ord("R")):
                if found and res["warped"] is not None:
                    worker.submit(res["warped"], res["rows"], res["cols"], force=True)
            elif key in (ord("f"), ord("F")):
                worker.use_secondary_features = not worker.use_secondary_features
                print(f"Secondary Features (Holes + Aspect Ratio): {'ON' if worker.use_secondary_features else 'OFF'}")
                if found and res["warped"] is not None:
                    worker.submit(res["warped"], res["rows"], res["cols"], force=True)
            elif key in (ord("g"), ord("G")):
                if solution is not None:
                    print(format_solution_report(solution, words))
                else:
                    print("No solved grid yet.")
            elif key in (ord("e"), ord("E")):
                if solution is not None:
                    report_count += 1
                    report_path = os.path.join(
                        snapshot_dir, f"low_conf_report_{report_count:02d}.png"
                    )
                    save_low_confidence_report(solution, top_n=5, output_path=report_path)
                else:
                    print("No solved grid yet to export report.")
            elif key in (ord("s"), ord("S")):
                snapshot_count += 1
                filename = os.path.join(snapshot_dir, f"snapshot_{snapshot_count:02d}.png")
                cv.imwrite(filename, frame)
                print(f"Saved snapshot: {filename}")
                if found and res["warped"] is not None:
                    warped_name = os.path.join(snapshot_dir, f"warped_{snapshot_count:02d}.png")
                    cv.imwrite(warped_name, res["warped"])
                    print(f"Saved warped grid: {warped_name}")

    except KeyboardInterrupt:
        print("Stopped by user.")
    finally:
        worker.stop()
        video.release()
        cv.destroyAllWindows()

        print("\n" + "=" * 68)
        print("FINAL PIPELINE EVALUATION SUMMARY")
        print("-" * 68)
        if fps_history:
            print(f"  Frames Processed : {len(fps_history)}")
            print(f"  Median FPS       : {np.median(fps_history):.2f} ({'PASS' if np.median(fps_history) >= 15 else 'FAIL'} >= 15 FPS)")
            print(f"  Mean Capture (T1): {np.mean(capture_history):.2f} ms")
            print(f"  Mean Grid    (T2): {np.mean(detect_history):.2f} ms")
        if worker.solve_history_ms:
            print(f"  Mean Search  (T3): {np.mean(worker.solve_history_ms):.2f} ms ({len(worker.solve_history_ms)} solves)")
        sol, _ = worker.get_latest()
        if sol is not None:
            print(f"  Last Words Found : {len(sol['found'])}/{len(words)} -> {list(sol['found'].keys())}")
        print("=" * 68)


if __name__ == "__main__":
    run_pipeline(
        source=0,
        words_file="words.txt",
    )