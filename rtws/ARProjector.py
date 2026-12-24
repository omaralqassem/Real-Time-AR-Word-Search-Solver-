import numpy as np
import cv2 as cv

from .arabic import put_text


WORD_COLORS = [
    (0, 220, 0),
    (255, 180, 0),
    (0, 165, 255),
    (255, 0, 200),
    (0, 255, 255),
    (255, 100, 100),
]



class ARProjector:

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
        #smooth corners using EMA to reduce jitter (or snap immediately if paper moves > 45px)
        if self.smooth_corners is None or np.max(np.linalg.norm(pts - self.smooth_corners, axis=1)) > 45.0:
            self.smooth_corners = pts.copy()
        else:
            self.smooth_corners = self.ema_alpha * pts + (1.0 - self.ema_alpha) * self.smooth_corners
        #compute inverse perspective transform  to map flat overlay onto the tilted paper in camera view
        w, h = cols * cell_size, rows * cell_size
        dst_sq = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        H_inv = cv.getPerspectiveTransform(dst_sq, self.smooth_corners)
        #measure reprojection error in pixels between projected and raw corners to evaluate tracking accuracy
        proj = cv.perspectiveTransform(dst_sq.reshape(-1, 1, 2), H_inv).reshape(4, 2)
        corner_err = float(np.mean(np.linalg.norm(proj - pts, axis=1)))
        return self.smooth_corners, H_inv, corner_err

    def _build_warped_layer(self, rows, cols, cell_size, found_dict, occ_mask):
        #create empty color canvas and alpha mask  for the flat grid
        h, w = rows * cell_size, cols * cell_size
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        alpha = np.zeros((h, w), dtype=np.uint8)
        thick = max(8, int(cell_size * 0.42))

        for idx, (word, matches) in enumerate(found_dict.items()):
            color = WORD_COLORS[idx % len(WORD_COLORS)]
            for occ_idx, m in enumerate(matches, start=1):
                # split word coordinates into visible segments to avoid drawing over occluded cells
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
                #drawing anti-aliased highlight lines at cell centers and place the word label on both layers
                for seg in segs:
                    p1 = (int((seg[0][1] + 0.5) * cell_size), int((seg[0][0] + 0.5) * cell_size))
                    p2 = (int((seg[-1][1] + 0.5) * cell_size), int((seg[-1][0] + 0.5) * cell_size))
                    cv.line(canvas, p1, p2, color, thick, cv.LINE_AA)
                    cv.line(alpha, p1, p2, 255, thick, cv.LINE_AA)

                if segs:
                    lx = int((segs[0][0][1] + 0.2) * cell_size)
                    ly = max(14, int((segs[0][0][0] + 0.25) * cell_size))
                    tag = f"{word}{' #' + str(occ_idx) if len(matches) > 1 else ''}{' (?)' if m['mismatches'] else ''}"
                    put_text(canvas, tag, (lx, ly), 0.48, color, 2)
                    put_text(alpha, tag, (lx, ly), 0.48, 255, 2)

        return canvas, alpha

    def project(self, frame, res, found_dict, alt_idx=0, free_path=False):
        if not found_dict:
            return frame, 0.0
        #smooth corners and get inverse perspective matrix plus tracking error
        rows, cols, cell_size = res["rows"], res["cols"], res["cell_size"]
        occ_mask = res["occluded_mask"]
        _, H_inv, corner_err = self.smooth_pose(res["corners"], rows, cols, cell_size)
        #cache the flat overlay layer so we only redraw when words, grid, or occlusion change
        found_sig = tuple((w, tuple((m["start"], m["end"], len(m["coords"]), m["mismatches"]) for m in ms)) for w, ms in found_dict.items())
        occ_key = occ_mask.tobytes() if occ_mask is not None else b""
        key = (found_sig, rows, cols, cell_size, occ_key, alt_idx if free_path else 0, free_path)
        if key != self._cache_key:
            if free_path:
                from .free_path import build_freepath_overlay

                self._canvas, self._alpha = build_freepath_overlay(
                    rows, cols, cell_size, found_dict, occ_mask, alt_idx=alt_idx
                )
            else:
                self._canvas, self._alpha = self._build_warped_layer(rows, cols, cell_size, found_dict, occ_mask)
            self._cache_key = key
        #warp overlay to camera perspective and blend semi-transparently  onto the frame
        fh, fw = frame.shape[:2]
        proj_bgr = cv.warpPerspective(self._canvas, H_inv, (fw, fh), flags=cv.INTER_LINEAR)
        proj_alpha = cv.warpPerspective(self._alpha, H_inv, (fw, fh), flags=cv.INTER_LINEAR)

        a = (proj_alpha.astype(np.float32) / 255.0)[..., None] * 0.48
        blended = frame.astype(np.float32) * (1.0 - a) + proj_bgr.astype(np.float32) * a
        return np.clip(blended, 0, 255).astype(np.uint8), corner_err