from collections import deque
import cv2 as cv
import numpy as np

from .grid import detect_grid, warp_grid, build_cell_map
from .search import extract_cells_and_features, classify_patch_grid, solve_grid
from .video import save_json

STATE_COLORS = {
    "SEARCH": (0, 200, 255),
    "LOCK": (255, 200, 0),
    "READ": (255, 120, 0),
    "TRACK": (0, 230, 0),
    "LOST": (0, 0, 255),
}

_CLAHE = cv.createCLAHE(2.5, (8, 8))
def normalize_lighting(gray):
    h, w = gray.shape[:2]
    small = cv.resize(gray, (max(1, w // 4), max(1, h // 4)), interpolation=cv.INTER_AREA)
    bg_small = cv.GaussianBlur(small, (0, 0), 6.25)
    bg = cv.resize(bg_small, (w, h), interpolation=cv.INTER_LINEAR)
    norm = cv.divide(gray, np.maximum(bg, 1), scale=255)
    clahe = _CLAHE.apply(norm)
    # Unsharp mask خفيف لتوضيح الأحرف البعيدة الممطوطة
    blur = cv.GaussianBlur(clahe, (0, 0), 1.2)
    return cv.addWeighted(clahe, 1.5, blur, -0.5, 0)


def blur_variance(gray, corners):
    x, y, w, h = cv.boundingRect(np.int32(corners))
    x0, y0 = max(0, x), max(0, y)
    roi = gray[y0:y + h, x0:x + w]
    if roi.size <= 128:
        return 0.0

    # قناع للرباعي المائل فقط لاستبعاد الخلفية الفارغة
    mask = np.zeros(roi.shape, dtype=np.uint8)
    shifted = np.int32(corners) - np.array([x0, y0])
    cv.fillConvexPoly(mask, shifted, 255)

    lap = cv.Laplacian(roi, cv.CV_32F)
    vals = lap[mask > 0]
    return float(vals.var()) if vals.size > 128 else 0.0


def estimate_tilt_deg(corners, rows, cols):
    pts = corners.reshape(4, 2)
    w = 0.5 * (np.linalg.norm(pts[1] - pts[0]) + np.linalg.norm(pts[2] - pts[3]))
    h = 0.5 * (np.linalg.norm(pts[3] - pts[0]) + np.linalg.norm(pts[2] - pts[1]))
    if w < 1 or h < 1 or not rows or not cols:
        return 0.0
    obs, exp = w / h, cols / rows
    return float(np.degrees(np.arccos(np.clip(min(obs / exp, exp / obs), 0.0, 1.0))))


def detect_occlusions(warped_bgr, rows, cols, bg_chroma=None):
    ycrcb = cv.cvtColor(warped_bgr, cv.COLOR_BGR2YCrCb).astype(np.float32)
    gray = cv.cvtColor(warped_bgr, cv.COLOR_BGR2GRAY)
    binary = cv.adaptiveThreshold(gray, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, 15, 6)

    bright = gray > np.percentile(gray, 70)
    if np.count_nonzero(bright) > 50:
        cur = np.median(ycrcb[bright][:, 1:], axis=0)
        bg_chroma = cur if bg_chroma is None else 0.85 * bg_chroma + 0.15 * cur
    elif bg_chroma is None:
        bg_chroma = np.array([128.0, 128.0], dtype=np.float32)

    h, w = gray.shape
    ys, xs = np.linspace(0, h, rows + 1, dtype=int), np.linspace(0, w, cols + 1, dtype=int)
    mask = np.zeros((rows, cols), dtype=bool)

    for r in range(rows):
        for c in range(cols):
            mh, mw = max(1, int((ys[r + 1] - ys[r]) * 0.15)), max(1, int((xs[c + 1] - xs[c]) * 0.15))
            cy = ycrcb[ys[r] + mh:ys[r + 1] - mh, xs[c] + mw:xs[c + 1] - mw]
            cb = binary[ys[r] + mh:ys[r + 1] - mh, xs[c] + mw:xs[c + 1] - mw]
            if cb.size == 0:
                continue
            chroma_shift = np.mean(np.linalg.norm(cy[:, :, 1:] - bg_chroma, axis=2) > 14.0)
            dark = np.mean(cy[:, :, 0] < 55.0)
            ink = np.mean(cb > 0)
            if chroma_shift > 0.30 or dark > 0.55 or ink > 0.62:
                mask[r, c] = True

    return mask, float(np.mean(mask)), bg_chroma


class GridTracker:
    def __init__(self, scale=0.5, min_score=0.55, warp_size=600, cell_size=48, blur_thresh=10.0, lang="en"):
        self.lang = lang
        self.scale = scale
        self.min_score = min_score
        self.warp_size = warp_size
        self.cell_size = cell_size
        self.blur_thresh = blur_thresh

        self.orb = cv.ORB_create(1200)
        self.bf = cv.BFMatcher(cv.NORM_HAMMING)
        self.total_frames = 0
        self.full_detect_frames = 0
        self.reset()

    def reset(self):
        self.state = "SEARCH"
        self.corners = self.H = self.H_inv = self.rows = self.cols = self.cell_map = None
        self.score = 0.0
        self.lock_hits = self.lock_fails = self.lost_hits = self.track_ticks = 0
        self.prev_gray = self.track_pts = None
        self.ref_kp = self.ref_des = self.ref_corners = None
        self.votes = deque(maxlen=5)
        self.warped_buf = deque(maxlen=5)
        self.bg_chroma = None
        self.last_grid_sig = None

    def _quad_mask(self, shape, corners, occ_mask=None):
        mask = np.zeros(shape, dtype=np.uint8)
        cv.fillConvexPoly(mask, np.int32(corners), 255)
        if occ_mask is not None and self.cell_map:
            rad = max(8, int(np.linalg.norm(corners[1] - corners[0]) / (2.0 * self.cols)))
            for (r, c), occ in np.ndenumerate(occ_mask):
                if occ and (r, c) in self.cell_map:
                    cx, cy = self.cell_map[(r, c)]["image_center"]
                    cv.circle(mask, (int(round(cx)), int(round(cy))), rad, 0, -1)
        return mask

    def _seed_points(self, gray, corners, occ_mask=None):
        pts = cv.goodFeaturesToTrack(
            gray, 160, 0.01, 6, mask=self._quad_mask(gray.shape, corners, occ_mask), blockSize=7
        )
        if pts is not None and len(pts) >= 12:
            self.track_pts = pts
            self.prev_gray = gray.copy()
        elif self.track_pts is None:
            self.track_pts = pts
            self.prev_gray = gray.copy()
    def _save_orb_ref(self, gray, corners):
        kp, des = self.orb.detectAndCompute(gray, self._quad_mask(gray.shape, corners))
        if des is not None and len(kp) >= 12:
            self.ref_kp, self.ref_des, self.ref_corners = kp, des, corners.copy()

    def _valid_quad(self, pts, shape):
        h, w = shape
        if np.isnan(pts).any() or (pts[:, 0] < -0.2 * w).any() or (pts[:, 0] > 1.2 * w).any():
            return False
        if (pts[:, 1] < -0.2 * h).any() or (pts[:, 1] > 1.2 * h).any():
            return False
        area = cv.contourArea(pts.astype(np.float32))
        return (0.02 * w * h <= area <= 0.95 * w * h) and cv.isContourConvex(np.int32(pts))

    def _track_pose(self, gray):
        if self.prev_gray is not None and self.track_pts is not None and len(self.track_pts) >= 12:
            p1, st1, _ = cv.calcOpticalFlowPyrLK(self.prev_gray, gray, self.track_pts, None, winSize=(21, 21), maxLevel=3)
            p0, st2, _ = cv.calcOpticalFlowPyrLK(gray, self.prev_gray, p1, None, winSize=(21, 21), maxLevel=3) if p1 is not None else (None, None, None)
            if p1 is not None and p0 is not None:
                fb = np.linalg.norm(self.track_pts - p0, axis=2).ravel()
                good = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb < 3.0)
                src, dst = self.track_pts[good].reshape(-1, 2), p1[good].reshape(-1, 2)
                if len(src) >= 10:
                    H_step, inl = cv.findHomography(src, dst, cv.RANSAC, 3.5)
                    if H_step is not None and inl is not None and inl.sum() >= 10:
                        inl = inl.ravel().astype(bool)
                        proj = cv.perspectiveTransform(src[inl].reshape(-1, 1, 2), H_step).reshape(-1, 2)
                        err = float(np.mean(np.linalg.norm(proj - dst[inl], axis=1)))
                        quad = cv.perspectiveTransform(self.corners.reshape(-1, 1, 2), H_step).reshape(4, 2)
                        if err <= 6.5 and self._valid_quad(quad, gray.shape):
                            self.track_pts = dst[inl].reshape(-1, 1, 2).astype(np.float32)
                            self.prev_gray = gray.copy()
                            return True, quad, err, int(inl.sum())

        if self.ref_des is not None:
            kp2, des2 = self.orb.detectAndCompute(gray, None)
            if des2 is not None and len(kp2) >= 12:
                good = [m[0] for m in self.bf.knnMatch(self.ref_des, des2, k=2) if len(m) == 2 and m[0].distance < 0.78 * m[1].distance]
                if len(good) >= 10:
                    src = np.float32([self.ref_kp[m.queryIdx].pt for m in good])
                    dst = np.float32([kp2[m.trainIdx].pt for m in good])
                    H_orb, inl = cv.findHomography(src, dst, cv.RANSAC, 4.5)
                    if H_orb is not None and inl is not None and inl.sum() >= 10:
                        inl = inl.ravel().astype(bool)
                        proj = cv.perspectiveTransform(src[inl].reshape(-1, 1, 2), H_orb).reshape(-1, 2)
                        err = float(np.mean(np.linalg.norm(proj - dst[inl], axis=1)))
                        quad = cv.perspectiveTransform(self.ref_corners.reshape(-1, 1, 2), H_orb).reshape(4, 2)
                        if err <= 5.5 and self._valid_quad(quad, gray.shape):
                            self._seed_points(gray, quad)
                            return True, quad, err, int(inl.sum())

        return False, None, 999.0, 0

    def _vote_letters(self, warped_norm, templates, use_sec, occ_mask):
        patches, holes, aspect, _ = extract_cells_and_features(warped_norm, self.rows, self.cols, size=templates["size"], lang=templates.get("lang", "en"))
        letters, conf, _ = classify_patch_grid(patches, templates, holes, aspect, use_sec, top_k=1)
        self.votes.append((letters, conf, occ_mask))
        self.warped_buf.append(warped_norm)

        voted = []
        for r in range(self.rows):
            row = []
            for c in range(self.cols):
                tally = {}
                for lg, cg, om in self.votes:
                    if not om[r, c] and lg[r][c] != "?":
                        tally[lg[r][c]] = tally.get(lg[r][c], 0.0) + float(cg[r, c])
                row.append(max(tally, key=tally.get) if tally else letters[r][c])
            voted.append(row)

        clean_warp = np.median(np.stack(self.warped_buf, axis=0), axis=0).astype(np.uint8)
        return letters, voted, clean_warp

    def update(self, frame, templates, use_secondary_features=True):
        self.total_frames += 1
        prev_state = self.state
        gray_raw = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        gray_trk = cv.GaussianBlur(gray_raw, (3, 3), 0)
        blur_score = blur_variance(gray_raw, self.corners) if self.corners is not None else 0.0
        is_blurry = blur_score < self.blur_thresh

        warped = occ_mask = solve_warp = None
        occ_ratio = reproj_err = 0.0
        inliers = 0

        if self.state == "SEARCH":
            self.full_detect_frames += 1
            det = detect_grid(frame, self.scale, self.min_score, self.warp_size, self.cell_size, self.lang)
            if det["found"] and det["rows"] and det["cols"]:
                self.corners, self.H, self.H_inv = det["corners"], det["H"], det["H_inv"]
                self.rows, self.cols, self.cell_map, self.score = det["rows"], det["cols"], det["cell_map"], det["score"]
                warped = det["warped"]
                self.lock_hits = 1
                self.lock_fails = 0
                self.state = "LOCK"
                self._seed_points(gray_trk, self.corners)
                self._save_orb_ref(gray_trk, self.corners)

        elif self.state == "LOCK":
            if self.track_pts is None or len(self.track_pts) < 25:
                self._seed_points(gray_trk, self.corners)
            ok, quad, reproj_err, inliers = self._track_pose(gray_trk)
            if ok:
                jitter = float(np.max(np.linalg.norm(quad - self.corners, axis=1)))
                self.corners = quad
                warped, self.H, self.H_inv = warp_grid(frame, quad, self.cols * self.cell_size, self.rows * self.cell_size)
                self.cell_map = build_cell_map(self.rows, self.cols, self.cell_size, self.H_inv)
                if not is_blurry and jitter <= 22.0:
                    self.lock_hits += 1
                    self.lock_fails = 0
                else:
                    self.lock_fails = getattr(self, "lock_fails", 0) + 1

                if self.lock_fails >= 12:
                    self.reset()
                elif self.lock_hits >= 2:
                    self._save_orb_ref(gray_trk, self.corners)
                    self.state = "READ"
            else:
                self.lock_fails = getattr(self, "lock_fails", 0) + 1
                if self.lock_fails >= 8:
                    self.reset()

        elif self.state in ("READ", "TRACK"):
            ok, quad, reproj_err, inliers = self._track_pose(gray_trk)
            if not ok:
                self.lost_hits = 1
                self.state = "LOST"
            else:
                self.corners = quad
                warped, self.H, self.H_inv = warp_grid(frame, quad, self.cols * self.cell_size, self.rows * self.cell_size)
                self.cell_map = build_cell_map(self.rows, self.cols, self.cell_size, self.H_inv)
                occ_mask, occ_ratio, self.bg_chroma = detect_occlusions(warped, self.rows, self.cols, self.bg_chroma)

                if self.track_pts is None or len(self.track_pts) < 50:
                    self._seed_points(gray_trk, self.corners, occ_mask)

                if self.state == "READ":
                    if not is_blurry and occ_ratio <= 0.35:
                        warped_norm = normalize_lighting(cv.cvtColor(warped, cv.COLOR_BGR2GRAY))
                        _, voted, clean_warp = self._vote_letters(warped_norm, templates, use_secondary_features, occ_mask)
                        if len(self.votes) >= 3:
                            sig = tuple(tuple(r) for r in voted)
                            if sig != self.last_grid_sig:
                                self.last_grid_sig = sig
                                solve_warp = clean_warp
                            self.state = "TRACK"
                            self.track_ticks = 0
                else:
                    self.track_ticks += 1
                    if not is_blurry and reproj_err <= 2.0 and occ_ratio <= 0.15 and (self.track_ticks % 12 == 0):
                        warped_norm = normalize_lighting(cv.cvtColor(warped, cv.COLOR_BGR2GRAY))
                        prev_voted = [list(r) for r in self.last_grid_sig] if self.last_grid_sig else None
                        inst, voted, clean_warp = self._vote_letters(warped_norm, templates, use_secondary_features, occ_mask)
                        if prev_voted:
                            vis = [(inst[r][c], prev_voted[r][c]) for r in range(self.rows) for c in range(self.cols) if not occ_mask[r, c]]
                            if len(vis) >= 12 and sum(a != b for a, b in vis) / len(vis) > 0.25:
                                self.votes.clear()
                                self.warped_buf.clear()
                                self.last_grid_sig = None
                                self._save_orb_ref(gray_trk, self.corners)
                                self.state = "READ"
                        if self.state == "TRACK":
                            sig = tuple(tuple(r) for r in voted)
                            if sig != self.last_grid_sig:
                                self.last_grid_sig = sig
                                solve_warp = clean_warp

        elif self.state == "LOST":
            ok, quad, reproj_err, inliers = self._track_pose(gray_trk)
            if ok:
                self.corners = quad
                warped, self.H, self.H_inv = warp_grid(frame, quad, self.cols * self.cell_size, self.rows * self.cell_size)
                self.cell_map = build_cell_map(self.rows, self.cols, self.cell_size, self.H_inv)
                self._seed_points(gray_trk, self.corners) 
                self.lost_hits = 0
                self.state = "TRACK"
            else:
                self.lost_hits += 1
                if self.lost_hits >= 15:
                    self.reset()

        found = self.state in ("LOCK", "READ", "TRACK") and self.corners is not None

        result = {
            "found": found,
            "state": self.state,
            "corners": self.corners,
            "H": self.H,
            "H_inv": self.H_inv,
            "warped": warped,
            "rows": self.rows,
            "cols": self.cols,
            "cell_size": self.cell_size,
            "cell_map": self.cell_map,
            "is_blurry": is_blurry,
            "reproj_err": reproj_err,
            "n_inliers": inliers,
            "tilt_deg": estimate_tilt_deg(self.corners, self.rows, self.cols) if found else 0.0,
            "occluded_mask": occ_mask,
            "occluded_ratio": occ_ratio,
            "full_detect_pct": 100.0 * self.full_detect_frames / max(self.total_frames, 1),
            "solve_warp": solve_warp,
        }
        if self.state != prev_state or solve_warp is not None or self.total_frames % 30 == 0:
            summary = {
                "found": bool(result["found"]),
                "state": result["state"],
                "corners": result["corners"].tolist() if result["corners"] is not None else None,
                "H": result["H"].tolist() if result["H"] is not None else None,
                "H_inv": result["H_inv"].tolist() if result["H_inv"] is not None else None,
                "warped_shape": list(result["warped"].shape) if result["warped"] is not None else None,
                "rows": int(result["rows"]) if result["rows"] is not None else None,
                "cols": int(result["cols"]) if result["cols"] is not None else None,
                "cell_size": int(result["cell_size"]),
                "is_blurry": bool(result["is_blurry"]),
                "reproj_err": float(result["reproj_err"]),
                "n_inliers": int(result["n_inliers"]),
                "tilt_deg": float(result["tilt_deg"]),
                "occluded_mask": result["occluded_mask"].tolist() if result["occluded_mask"] is not None else None,
                "occluded_ratio": float(result["occluded_ratio"]),
                "full_detect_pct": float(result["full_detect_pct"]),
                "solve_warp_shape": list(result["solve_warp"].shape) if result["solve_warp"] is not None else None,
            }
            save_json(summary, f"./res/t4_tracker_{result['state']}_summary.json")
        return result