import os
import cv2 as cv
import numpy as np

from .video import save_json
#downscale the frame for faster contour detection
def downscale_for_detection(frame, scale=0.5):
    h, w = frame.shape[:2]
    return cv.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv.INTER_AREA)

#removing the noise using median blur and applying adaptive and finding contours using retr tree to find also the inner contours
def preprocess_and_find_contours(image):
    blurred = cv.medianBlur(image, 3)
    gray = cv.cvtColor(blurred, cv.COLOR_BGR2GRAY)
    binary = cv.adaptiveThreshold(
        gray, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, 15, 5)
    edges = cv.Canny(gray, 80, 160)
    contours, _ = cv.findContours(binary, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)
    return binary, edges, contours


#consistent 4-corner ordering [TL, TR, BR, BL] 
def order_corners(corners):
    pts = np.array(corners, dtype=np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    clockwise = pts[np.argsort(angles)]
    tl_idx = np.argmin(clockwise[:, 0] + clockwise[:, 1])
    return np.roll(clockwise, -tl_idx, axis=0)

# refine corner positions to sub-pixel accuracy; revert any corner that shifts > 15px as a safety fallback
def refine_corners_subpix(frame, corners):
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    pts = corners.reshape(-1, 1, 2).astype(np.float32).copy()
    criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    refined = cv.cornerSubPix(gray, pts, (7, 7), (-1, -1), criteria).reshape(4, 2)
    bad = np.linalg.norm(refined - corners, axis=1) > 15.0
    refined[bad] = corners[bad]
    return refined

# flatten the tilted grid into a top-down view
def warp_grid(image, corners, w, h):
    src = np.float32(corners)
    dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    H = cv.getPerspectiveTransform(src, dst)
    H_inv = cv.getPerspectiveTransform(dst, src)
    return cv.warpPerspective(image, H, (w, h), flags=cv.INTER_CUBIC), H, H_inv


def estimate_axis_count(profile, min_cells=8, max_cells=16):
    length = len(profile)
    smooth = np.convolve(profile, np.ones(3) / 3.0, mode="same")
    has_lines = np.sum(profile > 0.65) >= (min_cells - 1)

    best_n, best_score = None, -1.0
    for n in range(min_cells, max_cells + 1):
        step = length / n
        tol = max(1, int(round(0.08 * step)))
        rad = max(1, int(round(0.20 * step)))

        b_vals = []
        for k in range(1, n):
            b = int(round(k * step))
            win = smooth[max(0, b - tol):min(length, b + tol + 1)]
            b_vals.append(win.max() if has_lines else win.min())

        c_vals = []
        for k in range(n):
            c = int(round((k + 0.5) * step))
            win = smooth[max(0, c - rad):min(length, c + rad + 1)]
            c_vals.append(win.mean())

        b_score = 0.5 * (np.mean(b_vals) + np.median(b_vals))
        c_score = np.median(c_vals)
        score = (b_score - c_score) if has_lines else (c_score - b_score)

        if score > best_score:
            best_n, best_score = n, score

    return best_n if best_score > 0.02 else None


def estimate_axis_count_spectral(profile, min_cells=8, max_cells=16, grid_len=None, min_prominence=5.0):
    n = len(profile)
    total = grid_len or n
    p = (profile - profile.mean()) * np.hanning(n)
    spec = np.abs(np.fft.rfft(p, 16384))
    freq = np.arange(len(spec)) * n / 16384.0 * (total / n)  # cycles over the whole grid width
    scores = {k: spec[np.abs(freq - k) < 0.45].max() for k in range(min_cells, max_cells + 1)}
    band = spec[(freq >= min_cells - 0.5) & (freq <= max_cells + 0.5)]
    best = max(scores, key=scores.get)
    return best if scores[best] >= min_prominence * (np.median(band) + 1e-9) else None


def estimate_grid_dimensions(warped, min_cells=8, max_cells=16, lang="en"):
    gray = cv.cvtColor(warped, cv.COLOR_BGR2GRAY) if warped.ndim == 3 else warped
    binary = cv.adaptiveThreshold(
        gray, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, 15, 5
    )
    m = max(2, int(0.02 * min(binary.shape)))
    ink = (binary[m:-m, m:-m] > 0).astype(np.float32)

    if lang == "ar":
        rows = estimate_axis_count_spectral(ink.mean(axis=1), min_cells, max_cells, binary.shape[0])
        cols = estimate_axis_count_spectral(ink.mean(axis=0), min_cells, max_cells, binary.shape[1])
        if rows is not None and cols is not None:
            return rows, cols

    rows = estimate_axis_count(ink.mean(axis=1), min_cells, max_cells)
    cols = estimate_axis_count(ink.mean(axis=0), min_cells, max_cells)
    return rows, cols

# score a candidate quad by checking ink density, 4x4 block uniformity
def score_grid_candidate(binary, quad, size=200):
    warped, _, _ = warp_grid(binary, quad, size, size)
    m = max(4, int(size * 0.05))
    ink = (warped[m:-m, m:-m] > 0).astype(np.float32)
    if not (0.03 <= ink.mean() <= 0.55):
        return 0.0
    bh, bw = ink.shape[0] // 4, ink.shape[1] // 4
    blocks = [
        ink[r * bh:(r + 1) * bh, c * bw:(c + 1) * bw].mean()
        for r in range(4)
        for c in range(4)
    ]
    filled = sum(0.015 <= d <= 0.60 for d in blocks)
    if filled < 13:
        return 0.0
    uniformity = max(0.0, 1.0 - np.std(blocks) / (np.mean(blocks) + 1e-6))
    mods = []
    for axis in (1, 0):
        prof = np.convolve(ink.mean(axis=axis), np.ones(3) / 3.0, mode="same")
        p10, p90 = np.percentile(prof, [10, 90])
        mod = (p90 - p10) / (p90 + 1e-6)
        mid = 0.5 * sum(np.percentile(prof, [15, 85]))
        above = prof > mid
        bands = int(np.sum(above[1:] & ~above[:-1]) + above[0])
        if mod < 0.45 or not (6 <= bands <= 40):
            return 0.0
        mods.append(mod)

    return 0.4 * (filled / 16.0) + 0.3 * uniformity + 0.3 * min(mods)

# filter contours to valid convex quads and pick the highest-scoring puzzle grid
def select_grid_frame(binary, contours, min_score=0.55):
    frame_area = binary.shape[0] * binary.shape[1]
    all_quads = []
    best_quad, best_score = None, 0.0
    for cnt in contours:
        area = cv.contourArea(cnt)
        if not (0.04 * frame_area <= area <= 0.92 * frame_area):
            continue
        approx = cv.approxPolyDP(cnt, 0.02 * cv.arcLength(cnt, True), True)
        if len(approx) != 4 or not cv.isContourConvex(approx):
            continue

        quad = approx.reshape(4, 2).astype(np.float32)
        sides = [np.linalg.norm(quad[(i + 1) % 4] - quad[i]) for i in range(4)]
        if min(sides) < 20 or max(sides) / (min(sides) + 1e-6) > 4.5:
            continue

        all_quads.append(quad)
        score = score_grid_candidate(binary, quad)
        if score >= min_score and score > best_score:
            best_quad, best_score = quad, score

    return best_quad, best_score, all_quads

# Map each (row, col) cell to its warped center, projected camera-frame center and valid neighbors
def build_cell_map(rows, cols, cell_size, H_inv):
    cell_map = {}
    for r in range(rows):
        for c in range(cols):
            cx = (c + 0.5) * cell_size
            cy = (r + 0.5) * cell_size
            px, py, pw = H_inv @ np.array([cx, cy, 1.0])
            neighbors = [
                (r + dr, c + dc)
                for dr in (-1, 0, 1)
                for dc in (-1, 0, 1)
                if (dr or dc) and 0 <= r + dr < rows and 0 <= c + dc < cols
            ]
            cell_map[(r, c)] = {
                "row": r,
                "col": c,
                "warped_center": (cx, cy),
                "image_center": (float(px / pw), float(py / pw)),
                "neighbors": neighbors,
            }
    return cell_map
# tighten outer box inward to remove blank padding around borderless grids, then re-warp and rebuild cell_map
def tighten_corners_to_letters(full_frame, corners, warped, H_inv, rows, cols, cell_size):
    if warped is None or H_inv is None or not rows or not cols:
        return corners, warped, None, H_inv, None

    gray = cv.cvtColor(warped, cv.COLOR_BGR2GRAY) if warped.ndim == 3 else warped
    H, W = gray.shape[:2]

    by, bx = max(2, int(H * 0.04)), max(2, int(W * 0.04))
    inner = gray[by:H - by, bx:W - bx]
    bw = cv.adaptiveThreshold(
        inner, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, 15, 8
    )

    # skip boards that already have inner grid lines
    if (
        np.sum((bw > 0).mean(axis=1) > 0.65) >= (rows - 1)
        or np.sum((bw > 0).mean(axis=0) > 0.65) >= (cols - 1)
    ):
        return corners, warped, None, H_inv, None

    ys = np.where((bw > 0).mean(axis=1) > 0.015)[0] + by
    xs = np.where((bw > 0).mean(axis=0) > 0.015)[0] + bx
    if len(ys) < 10 or len(xs) < 10:
        return corners, warped, None, H_inv, None

    y0, y1 = float(ys[0]), float(ys[-1])
    x0, x1 = float(xs[0]), float(xs[-1])

    pitch_x = (x1 - x0) / max(cols - 0.5, 1.0)
    pitch_y = (y1 - y0) / max(rows - 0.5, 1.0)
    cx0 = max(0.0, x0 - 0.25 * pitch_x)
    cx1 = min(float(W), x1 + 0.25 * pitch_x)
    cy0 = max(0.0, y0 - 0.25 * pitch_y)
    cy1 = min(float(H), y1 + 0.25 * pitch_y)

    # safety clamp: never shrink more than 12% on any side
    cx0 = min(cx0, 0.12 * W)
    cx1 = max(cx1, 0.88 * W)
    cy0 = min(cy0, 0.12 * H)
    cy1 = max(cy1, 0.88 * H)

    warp_quad = np.array(
        [[cx0, cy0], [cx1, cy0], [cx1, cy1], [cx0, cy1]], dtype=np.float32
    ).reshape(-1, 1, 2)
    tight_corners = cv.perspectiveTransform(warp_quad, H_inv).reshape(4, 2)

    tight_warped, H_new, H_inv_new = warp_grid(
        full_frame, tight_corners, cols * cell_size, rows * cell_size
    )
    tight_cell_map = build_cell_map(rows, cols, cell_size, H_inv_new)
    return tight_corners, tight_warped, H_new, H_inv_new, tight_cell_map

def detect_grid(full_frame, scale=0.5, min_score=0.55, warp_size=600, cell_size=64, lang="en"):
    small = downscale_for_detection(full_frame, scale)

    # adaptive threshold + canny + contour extraction
    binary, edges, contours = preprocess_and_find_contours(small)

    #filter to convex quads and choose grid Frame 
    best_quad, score, all_quads = select_grid_frame(binary, contours, min_score)

    result = {
        "found": False,
        "score": 0.0,
        "small_frame": small,
        "binary": binary,
        "edges": edges,
        "candidates": all_quads,
        "corners": None,
        "warped": None,
        "H": None,
        "H_inv": None,
        "rows": None,
        "cols": None,
        "cell_map": None,
    }
    if best_quad is None:
        return result

    sx = full_frame.shape[1] / small.shape[1]
    sy = full_frame.shape[0] / small.shape[0]
    raw_corners = best_quad * np.array([sx, sy], dtype=np.float32)

    corners = order_corners(raw_corners)
    corners = refine_corners_subpix(full_frame, corners)
    warped, H, H_inv = warp_grid(full_frame, corners, warp_size, warp_size)
    rows, cols = estimate_grid_dimensions(warped, lang=lang)

    result.update(found=True, score=score, corners=corners, warped=warped, H=H, H_inv=H_inv)
    if rows is None or cols is None:
        return result

    warped_sq, H, H_inv = warp_grid(full_frame, corners, cols * cell_size, rows * cell_size)
    corners, warped_sq, H_new, H_inv_new, cell_map_new = tighten_corners_to_letters(
        full_frame, corners, warped_sq, H_inv, rows, cols, cell_size
    )
    if H_new is not None:
        H, H_inv, cell_map = H_new, H_inv_new, cell_map_new
    else:
        cell_map = build_cell_map(rows, cols, cell_size, H_inv)

    result.update(corners=corners, warped=warped_sq, H=H, H_inv=H_inv, rows=rows, cols=cols, cell_map=cell_map)
    summary = {
        "found": bool(result["found"]),
        "score": float(result["score"]),
        "small_frame_shape": list(result["small_frame"].shape) if result["small_frame"] is not None else None,
        "binary_shape": list(result["binary"].shape) if result["binary"] is not None else None,
        "edges_shape": list(result["edges"].shape) if result["edges"] is not None else None,
        "candidates_count": len(result["candidates"]) if result["candidates"] is not None else 0,
        "candidates": [
            q.tolist() if isinstance(q, np.ndarray) else q
            for q in (result["candidates"] or [])
        ],
        "corners": result["corners"].tolist() if result["corners"] is not None else None,
        "warped_shape": list(result["warped"].shape) if result["warped"] is not None else None,
        "H": result["H"].tolist() if result["H"] is not None else None,
        "H_inv": result["H_inv"].tolist() if result["H_inv"] is not None else None,
        "rows": int(result["rows"]) if result["rows"] is not None else None,
        "cols": int(result["cols"]) if result["cols"] is not None else None,
    }
    save_json(summary,"./res/t2_grid_summary.json" )
    return result


def test_snapshots(folder="snapshots"):
    for name in sorted(os.listdir(folder)):
        if not name.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        img = cv.imread(os.path.join(folder, name))
        if img is None:
            continue
        res = detect_grid(img)
        print(f"{name} -> found={res['found']}, size={res['rows']}x{res['cols']}")
        vis = img.copy()
        if res["found"]:
            cv.polylines(vis, [np.int32(res["corners"])], True, (0, 255, 0), 3)
            if res["cell_map"]:
                for cell in res["cell_map"].values():
                    x, y = cell["image_center"]
                    cv.circle(vis, (int(round(x)), int(round(y))), 3, (0, 0, 255), -1)
            cv.imshow("warped", res["warped"])

        cv.imshow("dsetected", vis)
        if (cv.waitKey(0) & 0xFF) == 27:
            break
    cv.destroyAllWindows()

if __name__ == "__main__":
    test_snapshots("snapshots")