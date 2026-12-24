import os
import time
import cv2 as cv
import numpy as np

from .ARProjector import WORD_COLORS, ARProjector
from .arabic import detect_language, put_text, text_width
from .search_worker import SearchWorker
from .video import VideoSource, show_text_window, save_json
from .search import (
    load_words_from_file,
    generate_letter_templates,
    format_solution_report,
    save_low_confidence_report, save_confusion_matrix_report, save_solution_report
)
from .tracker import GridTracker, STATE_COLORS



def draw_status_bar(frame, words, found_dict, state, fps, med_fps, corner_err, debug=False, paused=False, lang="en"):
    h, w = frame.shape[:2]
    bar_h = 68
    overlay = frame.copy()
    cv.rectangle(overlay, (0, 0), (w, bar_h), (20, 24, 32), -1)
    frame = cv.addWeighted(overlay, 0.78, frame, 0.22, 0)

    st_col = STATE_COLORS.get(state, (255, 255, 255))
    fps_col = (0, 255, 0) if (not paused and med_fps >= 15.0) else (0, 80, 255)
    cv.putText(frame, f"FPS: {fps:.1f} (Med {med_fps:.1f})", (14, 24), cv.FONT_HERSHEY_SIMPLEX, 0.62, fps_col, 2, cv.LINE_AA)
    cv.putText(frame, f"STATE: {state}{'[PAUSED]' if paused else ''}", (240, 24), cv.FONT_HERSHEY_SIMPLEX, 0.62, st_col, 2, cv.LINE_AA)
    cv.putText(frame, f"ProjErr: {corner_err:.2f}px | Debug(d): {'ON' if debug else 'OFF'} | Reset(r)", (510, 24),
               cv.FONT_HERSHEY_SIMPLEX, 0.54, (200, 210, 220), 1, cv.LINE_AA)

    found_keys = list(found_dict.keys()) if found_dict else []
    color_map = {word: WORD_COLORS[idx % len(WORD_COLORS)] for idx, word in enumerate(found_keys)}

    rtl = lang == "ar" 
    x = w - 14 if rtl else 14
    for word in words:
        if word in color_map:
            col = color_map[word]
            doubt = "?" if found_dict[word][0]["mismatches"] > 0 else ""
            label = f"[{word}{doubt}]"
        else:
            col = (120, 120, 150)
            label = word
        label_w = text_width(label, 0.56, 2)
        put_text(frame, label, (x - label_w if rtl else x, 54), 0.56, col, 2)
        x += -(label_w + 14) if rtl else label_w + 14
        if (x < 80) if rtl else (x > w - 80):
            break

    return frame


def run_pipeline(source=0, words_file="words.txt", mirror=False, width=1280, height=720, snapshot_dir="snapshots", free_path=False, lang="auto"):
    if lang == "auto":
        lang = detect_language(words_file) if os.path.exists(words_file) else "en"
    default_words = ["كاميرا", "رؤية", "مصفوفة", "حاسوب", "صورة"] if lang == "ar" else ["PYTHON", "VISION", "OPENCV", "MATRIX", "LEVEL"]
    words = load_words_from_file(words_file, lang) if os.path.exists(words_file) else default_words
    video = VideoSource(source, width=width, height=height)
    templates = generate_letter_templates(size=24, lang=lang)
    tracker = GridTracker(lang=lang)
    projector = ARProjector()
    worker = SearchWorker(templates, words, free_path=free_path)
    os.makedirs(snapshot_dir, exist_ok=True)
    alt_idx = 0
    paused = debug = False
    frame = res = last_warp = last_printed = None
    snap_cnt = rep_cnt = 0
    cm_cnt = 0
    sig_cnt=0
    TRUE_GRID = [
        list("GXEDDATA"),
        list("VLFLOWVS"),
        list("AIQNWQHY"),
        list("VNJBOAVN"),
        list("GEVYCDVC"),
        list("VRPTOTEE"),
        list("MMIEDFPD"),
        list("AYBDEDQG"),
    ]
    prev_t = time.perf_counter()
    fps = med_fps = t_cap = t_trk = corner_err = 0.0
    fps_hist, err_hist = [], []

    try:
        search_frames = 0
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
                

                if res["solve_warp"] is not None and not worker.is_locked():
                    last_warp = res["solve_warp"]
                    worker.submit(last_warp, res["rows"], res["cols"], force=True)

                if res["state"] == "SEARCH":
                    search_frames += 1
                    if search_frames > 30:
                        worker.clear()
                        projector.reset()
                        last_warp = last_printed = None
                        alt_idx = 0
                else:
                    search_frames = 0
                    
            sol, t_sol = worker.get_latest()
            if sol is not None:
                sig = tuple(sorted(sol["found"].keys()))
                if sig and sig != last_printed:
                    print(format_solution_report(sol, words))
                    save_solution_report(sol, words, f"./res/t3_{sig}_summary_report.json")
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
                    vis, corner_err = projector.project(vis, res, sol["found"], alt_idx=alt_idx, free_path=free_path)

                if debug and res["cell_map"]:
                    occ = res["occluded_mask"]
                    for (r, c), cell in res["cell_map"].items():
                        pt = tuple(np.int32(np.round(cell["image_center"])))
                        cv.circle(vis, pt, 3, (0, 140, 255) if (occ is not None and occ[r, c]) else (0, 0, 255), -1)
            
            vis = draw_status_bar(vis, words, sol["found"] if sol else None, st, fps, med_fps, corner_err, debug, paused, lang)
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
                            alt_idx = 0
            elif key in (ord("f"), ord("F")):
                worker.use_secondary_features = not worker.use_secondary_features
                if last_warp is not None:
                    worker.submit(last_warp, res["rows"], res["cols"], force=True)
            elif key in (ord("g"), ord("G")) and sol:
                save_solution_report(sol, words, f"./res/t3_full_summary_report.json")
            elif key in (ord("c"), ord("C")) and sol:
                pred_grid = sol["letter_grid"]
                if len(pred_grid) == len(TRUE_GRID) and len(pred_grid[0]) == len(TRUE_GRID[0]):
                    cm_cnt += 1
                    png_path = os.path.join(snapshot_dir, f"./snapshots/confusion_matrix_{cm_cnt:02d}.png")
                    json_path = os.path.join(snapshot_dir, f"./res/confusion_matrix_{cm_cnt:02d}.json")
                    cm_res = save_confusion_matrix_report(TRUE_GRID, pred_grid, output_path=png_path, show=False)
                    save_json({
                        "accuracy": float(cm_res["accuracy"]),
                        "total": int(cm_res["total"]),
                        "correct": int(cm_res["correct"]),
                        "labels": cm_res["labels"],
                        "top_errors": [
                            {"true": t, "pred": p, "count": int(cnt)}
                            for (t, p), cnt in cm_res["top_errors"]
                        ],
                        "detailed_errors": [
                            {"coord": list(err["coord"]), "true": err["true"], "pred": err["pred"]}
                            for err in cm_res["detailed_errors"]
                        ],
                        "confusion_matrix": cm_res["confusion_matrix"].tolist(),
                    }, json_path)
                    print(f"[CM] Saved {png_path} and {json_path}")
                else:
                    print(
                        f"[CM] Grid size mismatch: pred={len(pred_grid)}x{len(pred_grid[0])}, true={len(TRUE_GRID)}x{len(TRUE_GRID[0])}")
            elif key in (ord("e"), ord("E")) and sol:
                rep_cnt += 1
                save_low_confidence_report(sol, top_n=5, output_path=os.path.join(snapshot_dir, f"low_conf_{rep_cnt:02d}.png"))
            elif key in (ord("s"), ord("S")):
                snap_cnt += 1
                cv.imwrite(os.path.join(snapshot_dir, f"solution_snapshot_{snap_cnt:02d}.png"), vis)
            elif key in (ord("n"), ord("N")) and free_path:
                alt_idx += 1
    finally:
        worker.stop()
        video.release()
        cv.destroyAllWindows()
        if fps_hist:
            mean_err = float(np.mean(err_hist)) if err_hist else 0.0
            print(f"\nMedian FPS: {np.median(fps_hist):.2f} | FullDet%: {100.0 * tracker.full_detect_frames / max(tracker.total_frames, 1):.2f}% | CornerProjErr: {mean_err:.2f}px")