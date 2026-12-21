import os
import string
from typing import Dict, List, Optional, Tuple

import cv2 as cv
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np


from .video import save_json


DIRECTIONS: List[Tuple[int, int, str]] = [
    (0, 1, "R"), (0, -1, "L"), (1, 0, "D"), (-1, 0, "U"),
    (1, 1, "DR"), (1, -1, "DL"), (-1, 1, "UR"), (-1, -1, "UL"),
]
DEFAULT_FONTS = [cv.FONT_HERSHEY_SIMPLEX, cv.FONT_HERSHEY_DUPLEX, cv.FONT_HERSHEY_TRIPLEX, cv.FONT_HERSHEY_COMPLEX]
ALPHABET = np.array(list(string.ascii_uppercase))
EXPECTED_HOLES: Dict[str, int] = {ch: (2 if ch == "B" else 1 if ch in "ADOPQR" else 0) for ch in string.ascii_uppercase}
WIDE_LETTERS = {"M", "W"}


def load_words_from_file(filepath: str, lang: str = "en"):
    words: List[str] = []
    seen = set()
    with open(filepath, "r", encoding="utf-8-sig") as f:
        for token in f.read().replace(",", " ").replace("،", " ").split():
            if lang == "ar":
                from .arabic import normalize_arabic_word
                clean = normalize_arabic_word(token)
            else:
                clean = "".join(ch for ch in token.strip().upper() if ch.isalpha())
            if clean and clean not in seen:
                seen.add(clean)
                words.append(clean)
    return words


def _center_and_resize_binary(binary_mask: np.ndarray, size: int = 24, pad: int = 3):
    ys, xs = np.nonzero(binary_mask)
    canvas = np.zeros((size, size), dtype=np.float32)
    if len(xs) == 0:
        return canvas
    crop = binary_mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    target, (h, w) = size - 2 * pad, crop.shape
    scale = min(target / max(h, 1), target / max(w, 1))
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv.resize(crop, (new_w, new_h), interpolation=cv.INTER_AREA)
    y_off, x_off = (size - new_h) // 2, (size - new_w) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = (resized > 127).astype(np.float32)
    return canvas


def _zero_mean_unit_norm(mat: np.ndarray):
    centered = mat - mat.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    out = np.zeros_like(centered, dtype=np.float32)
    valid = norms[:, 0] > 1e-6
    out[valid] = centered[valid] / norms[valid]
    return out


def generate_letter_templates(size: int = 24, fonts: Optional[List[int]] = None, thicknesses: Tuple[int, ...] = (1, 2, 3), lang: str = "en"):
    if lang == "ar":
        from .arabic import generate_arabic_templates
        return generate_arabic_templates()
    fonts = fonts or DEFAULT_FONTS
    vectors = []
    for ch in string.ascii_uppercase:
        for font in fonts:
            for thick in thicknesses:
                raw = np.zeros((64, 64), dtype=np.uint8)
                cv.putText(raw, ch, (12, 50), font, 1.4, 255, thick, cv.LINE_AA)
                _, binary = cv.threshold(raw, 127, 255, cv.THRESH_BINARY)
                vectors.append(_center_and_resize_binary(binary, size=size).ravel())
    norm_mat = _zero_mean_unit_norm(np.stack(vectors, axis=0).astype(np.float32))
    return {"size": size, "matrix": norm_mat, "per_letter": len(fonts) * len(thicknesses)}


def extract_secondary_features(clean_binary: np.ndarray):
    ys, xs = np.nonzero(clean_binary)
    if len(xs) == 0:
        return 0, 1.0
    crop = clean_binary[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    padded = cv.copyMakeBorder(crop, 2, 2, 2, 2, cv.BORDER_CONSTANT, value=0)
    contours, hierarchy = cv.findContours(padded, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
    holes = 0
    if hierarchy is not None:
        min_hole_area = max(4.0, 0.015 * h * w)
        holes = sum(1 for i, hier in enumerate(hierarchy[0]) if hier[3] != -1 and cv.contourArea(contours[i]) >= min_hole_area)
    return min(holes, 2), float(w) / max(float(h), 1.0)


def normalize_cell_patch(cell_gray: np.ndarray, size: int = 24, margin_ratio: float = 0.14):
    h, w = cell_gray.shape
    mh, mw = int(h * margin_ratio), int(w * margin_ratio)
    inner = cell_gray[mh:h - mh, mw:w - mw] if (h > 2 * mh + 4 and w > 2 * mw + 4) else cell_gray
    blurred = cv.GaussianBlur(inner, (3, 3), 0)
    block_size = max(11, (min(inner.shape) // 2) | 1)
    binary = cv.adaptiveThreshold(blurred, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, block_size, 8)
    num_labels, labels, stats, centroids = cv.connectedComponentsWithStats(binary, connectivity=8)
    clean = np.zeros_like(binary)
    ih, iw = inner.shape
    min_area = max(8, int(0.01 * ih * iw))
    for lbl in range(1, num_labels):
        cx, cy = centroids[lbl]
        if stats[lbl, cv.CC_STAT_AREA] >= min_area and (0.08 * iw <= cx <= 0.92 * iw) and (0.08 * ih <= cy <= 0.92 * ih):
            clean[labels == lbl] = 255
    holes, aspect_ratio = extract_secondary_features(clean)
    return _center_and_resize_binary(clean, size=size), holes, aspect_ratio


def extract_cells_and_features(warped_grid: np.ndarray, rows: int, cols: int, size: int = 24, margin_ratio: float = 0.14, lang: str = "en"):
    gray = warped_grid if warped_grid.ndim == 2 else cv.cvtColor(warped_grid, cv.COLOR_BGR2GRAY)
    if lang == "ar":
        from .arabic import extract_cells_and_features_ar
        return extract_cells_and_features_ar(gray, rows, cols, size=size, margin_ratio=margin_ratio)
    h, w = gray.shape
    ys, xs = np.linspace(0, h, rows + 1, dtype=int), np.linspace(0, w, cols + 1, dtype=int)
    patches_arr = np.zeros((rows, cols, size, size), dtype=np.float32)
    holes_grid = np.zeros((rows, cols), dtype=np.int32)
    aspect_grid = np.ones((rows, cols), dtype=np.float32)
    raw_cells: List[List[np.ndarray]] = []
    for r in range(rows):
        row_raw = []
        for c in range(cols):
            cell = gray[ys[r]:ys[r + 1], xs[c]:xs[c + 1]]
            patches_arr[r, c], holes_grid[r, c], aspect_grid[r, c] = normalize_cell_patch(cell, size=size, margin_ratio=margin_ratio)
            ch, cw = cell.shape
            mh, mw = int(ch * 0.10), int(cw * 0.10)
            row_raw.append(cell[mh:ch - mh, mw:cw - mw] if (ch > 2 * mh + 4 and cw > 2 * mw + 4) else cell)
        raw_cells.append(row_raw)
    return patches_arr, holes_grid, aspect_grid, raw_cells


def apply_secondary_feature_boost(letter_scores: np.ndarray, holes_flat: np.ndarray, aspect_flat: np.ndarray, hole_bonus: float = 0.06, aspect_bonus: float = 0.05):
    boosted = letter_scores.copy()
    for j, ch in enumerate(ALPHABET):
        boosted[:, j] += np.where(holes_flat == EXPECTED_HOLES[ch], hole_bonus, -hole_bonus * 0.7)
        if ch == "I":
            boosted[:, j] += np.where(aspect_flat < 0.42, aspect_bonus, -aspect_bonus)
        elif ch == "L":
            boosted[:, j] += np.where((aspect_flat >= 0.45) & (aspect_flat <= 0.85), aspect_bonus * 0.6, 0.0)
        elif ch in WIDE_LETTERS:
            boosted[:, j] += np.where(aspect_flat > 0.82, aspect_bonus * 0.7, -aspect_bonus * 0.5)
    return np.clip(boosted, -1.0, 1.0)


def classify_patch_grid(patches_2d: np.ndarray, template_bank: dict, holes_2d: Optional[np.ndarray] = None, aspect_2d: Optional[np.ndarray] = None, use_secondary_features: bool = True, top_k: int = 3):
    rows, cols, size, _ = patches_2d.shape
    n_cells = rows * cols
    alphabet = ALPHABET
    if template_bank.get("lang") == "ar":
        from .arabic import classify_scores_ar
        letter_scores, non_empty = classify_scores_ar(patches_2d, template_bank, holes_2d, use_secondary_features)
        alphabet = template_bank["alphabet"]
    else:
        flat_patches = patches_2d.reshape(n_cells, size * size)
        non_empty = np.count_nonzero(flat_patches, axis=1) > 0
        raw_scores = _zero_mean_unit_norm(flat_patches) @ template_bank["matrix"].T
        letter_scores = raw_scores.reshape(n_cells, 26, template_bank["per_letter"]).max(axis=2)
        if use_secondary_features and holes_2d is not None and aspect_2d is not None:
            letter_scores = apply_secondary_feature_boost(letter_scores, holes_2d.ravel(), aspect_2d.ravel())
    top_idx = np.argsort(-letter_scores, axis=1)[:, :top_k]
    letter_grid: List[List[str]] = []
    conf_grid = np.zeros((rows, cols), dtype=np.float32)
    candidates_grid: List[List[List[Tuple[str, float]]]] = []
    for r in range(rows):
        row_letters, row_cands = [], []
        for c in range(cols):
            fi = r * cols + c
            cands = [("?", 0.0)] * top_k if not non_empty[fi] else [(str(alphabet[j]), float(letter_scores[fi, j])) for j in top_idx[fi]]
            row_letters.append(cands[0][0])
            conf_grid[r, c] = cands[0][1]
            row_cands.append(cands)
        letter_grid.append(row_letters)
        candidates_grid.append(row_cands)
    return letter_grid, conf_grid, candidates_grid


def _is_low_confidence_cell(cands: List[Tuple[str, float]], low_conf_thresh: float = 0.88, low_margin_thresh: float = 0.08):
    top1, top2 = cands[0][1], (cands[1][1] if len(cands) > 1 else 0.0)
    return (top1 < low_conf_thresh) or ((top1 - top2) < low_margin_thresh)


def search_words(letter_grid: List[List[str]], words: List[str], candidates_grid: List[List[List[Tuple[str, float]]]], max_substitutions: int = 2, low_conf_thresh: float = 0.88, low_margin_thresh: float = 0.08, min_candidate_score: float = 0.55):
    rows, cols = len(letter_grid), (len(letter_grid[0]) if letter_grid else 0)
    results: Dict[str, List[dict]] = {}
    for raw_word in words:
        word = raw_word.strip().upper()
        wlen = len(word)
        if wlen == 0:
            continue
        is_palindrome = (word == word[::-1])
        exact_matches, tolerant_matches, seen_exact, seen_tol = [], [], set(), set()

        for r in range(rows):
            for c in range(cols):
                for dr, dc, dir_name in DIRECTIONS:
                    if not (0 <= r + dr * (wlen - 1) < rows and 0 <= c + dc * (wlen - 1) < cols):
                        continue
                    ok, coords, score_sum = True, [], 0.0
                    for k in range(wlen):
                        rr, cc = r + dr * k, c + dc * k
                        if letter_grid[rr][cc] != word[k]:
                            ok = False
                            break
                        coords.append((rr, cc))
                        score_sum += candidates_grid[rr][cc][0][1]
                    if ok:
                        s_pt, e_pt = coords[0], coords[-1]
                        key = (min(s_pt, e_pt), max(s_pt, e_pt)) if is_palindrome else (s_pt, e_pt)
                        if key not in seen_exact:
                            seen_exact.add(key)
                            exact_matches.append({
                                "word": word, "start": s_pt, "end": e_pt, "direction": (dr, dc), "dir_name": dir_name,
                                "coords": coords, "mismatches": 0, "status": "EXACT", "status_ar": "وُجدت بدقة",
                                "substitutions": [], "confidence": score_sum / wlen,
                            })
        if exact_matches:
            exact_matches.sort(key=lambda m: -m["confidence"])
            results[word] = exact_matches
            continue

        allowed_subs = min(max_substitutions, max(1, wlen // 3))
        if max_substitutions <= 0 or wlen < 3:
            continue
        for r in range(rows):
            for c in range(cols):
                for dr, dc, dir_name in DIRECTIONS:
                    if not (0 <= r + dr * (wlen - 1) < rows and 0 <= c + dc * (wlen - 1) < cols):
                        continue
                    subs, coords, score_sum, possible = [], [], 0.0, True
                    for k in range(wlen):
                        rr, cc = r + dr * k, c + dc * k
                        cands = candidates_grid[rr][cc]
                        coords.append((rr, cc))
                        if cands[0][0] == word[k]:
                            score_sum += cands[0][1]
                        else:
                            if not _is_low_confidence_cell(cands, low_conf_thresh, low_margin_thresh):
                                possible = False
                                break
                            alt = next(((rank + 1, ch, sc) for rank, (ch, sc) in enumerate(cands[1:], start=1) if ch == word[k] and sc >= min_candidate_score), None)
                            if alt is None:
                                possible = False
                                break
                            rank_num, ch, sc = alt
                            subs.append({"coord": (rr, cc), "read_as": cands[0][0], "corrected_to": ch, "candidate_rank": rank_num, "score": sc})
                            score_sum += sc
                            if len(subs) > allowed_subs:
                                possible = False
                                break
                    if possible and 1 <= len(subs) <= allowed_subs:
                        s_pt, e_pt = coords[0], coords[-1]
                        key = (min(s_pt, e_pt), max(s_pt, e_pt)) if is_palindrome else (s_pt, e_pt)
                        if key not in seen_tol:
                            seen_tol.add(key)
                            tolerant_matches.append({
                                "word": word, "start": s_pt, "end": e_pt, "direction": (dr, dc), "dir_name": dir_name,
                                "coords": coords, "mismatches": len(subs), "status": "FOUND_WITH_DOUBT",
                                "status_ar": "وُجدت مع شك", "substitutions": subs, "confidence": score_sum / wlen,
                            })
        if tolerant_matches:
            tolerant_matches.sort(key=lambda m: (m["mismatches"], -m["confidence"]))
            min_subs = tolerant_matches[0]["mismatches"]
            results[word] = [m for m in tolerant_matches if m["mismatches"] == min_subs]
    return results


def _unrotate_coord(r: int, c: int, orig_rows: int, orig_cols: int, rot_idx: int):
    if rot_idx == 0: return (r, c)
    if rot_idx == 1: return (orig_rows - 1 - c, r)
    if rot_idx == 2: return (orig_rows - 1 - r, orig_cols - 1 - c)
    if rot_idx == 3: return (c, orig_cols - 1 - r)
    raise ValueError(f"Invalid rot_idx: {rot_idx}")


def _rotate_patch_grid(patches_2d: np.ndarray, rot_idx: int):
    if rot_idx == 0:
        return patches_2d
    return np.rot90(np.rot90(patches_2d, k=-rot_idx, axes=(0, 1)), k=-rot_idx, axes=(2, 3))


def _rotate_feature_grids(holes_2d: np.ndarray, aspect_2d: np.ndarray, rot_idx: int):
    if rot_idx == 0:
        return holes_2d, aspect_2d
    rot_holes, rot_aspect = np.rot90(holes_2d, k=-rot_idx), np.rot90(aspect_2d, k=-rot_idx)
    if rot_idx in (1, 3):
        rot_aspect = 1.0 / np.maximum(rot_aspect, 1e-4)
    return rot_holes, rot_aspect


def _rotate_raw_cells(raw_cells: List[List[np.ndarray]], rot_idx: int):
    if rot_idx == 0:
        return raw_cells
    cv_rot = {1: cv.ROTATE_90_CLOCKWISE, 2: cv.ROTATE_180, 3: cv.ROTATE_90_COUNTERCLOCKWISE}[rot_idx]
    arr = np.empty((len(raw_cells), len(raw_cells[0])), dtype=object)
    for r in range(len(raw_cells)):
        for c in range(len(raw_cells[0])):
            arr[r, c] = cv.rotate(raw_cells[r][c], cv_rot)
    return np.rot90(arr, k=-rot_idx).tolist()


def solve_grid(warped_grid: np.ndarray, rows: int, cols: int, words: List[str], templates: Optional[dict] = None, max_mismatches: int = 2, try_rotations: bool = True, preferred_rot_idx: Optional[int] = None, use_secondary_features: bool = True, free_path: bool = False):
    if templates is None:
        templates = generate_letter_templates()
    lang = templates.get("lang", "en")
    patches_0, holes_0, aspect_0, raw_cells_0 = extract_cells_and_features(warped_grid, rows, cols, size=templates["size"], lang=lang)
    if not try_rotations:
        rot_order = [0]
    elif preferred_rot_idx in (0, 1, 2, 3):
        rot_order = [preferred_rot_idx] + [i for i in range(4) if i != preferred_rot_idx]
    else:
        rot_order = [0, 1, 2, 3]

    if free_path:
        from .free_path import search_words_trie

    best_result, best_rank = None, (-1, -1, -1.0)
    clean_words = [w.strip().upper() for w in words if w.strip()]
    target_count = len(clean_words)
    for rot_idx in rot_order:
        rot_patches = _rotate_patch_grid(patches_0, rot_idx)
        rot_holes, rot_aspect = _rotate_feature_grids(holes_0, aspect_0, rot_idx)
        grid_letters, conf_grid, cands_grid = classify_patch_grid(rot_patches, templates, holes_2d=rot_holes, aspect_2d=rot_aspect, use_secondary_features=use_secondary_features, top_k=3)
        if free_path:
            found = search_words_trie(grid_letters, clean_words, candidates_grid=cands_grid, max_substitutions=min(max_mismatches, 1))
        else:
            found = search_words(grid_letters, clean_words, candidates_grid=cands_grid, max_substitutions=max_mismatches)
        exact_count = sum(1 for ms in found.values() if ms[0]["mismatches"] == 0)
        mean_conf = float(np.mean(conf_grid))
        rank = (len(found), exact_count, mean_conf)
        if rank > best_rank:
            best_rank = rank
            mapped_found: Dict[str, List[dict]] = {}
            corrected_cells_rot = set()
            for w, matches in found.items():
                mapped_list = []
                for m in matches:
                    for sub in m["substitutions"]:
                        corrected_cells_rot.add(sub["coord"])
                    orig_coords = [_unrotate_coord(rr, cc, rows, cols, rot_idx) for rr, cc in m["coords"]]
                    mapped_list.append({**m, "start": orig_coords[0], "end": orig_coords[-1], "coords": orig_coords})
                mapped_found[w] = mapped_list
            word_results = {w: {"found": w in mapped_found, "occurrences": len(mapped_found.get(w, [])), "matches": mapped_found.get(w, [])} for w in clean_words}
            best_result = {
                "lang": lang, "rot_idx": rot_idx, "rotation_deg": rot_idx * 90, "letter_grid": grid_letters, "conf_grid": conf_grid,
                "candidates_grid": cands_grid, "holes_grid": rot_holes, "aspect_grid": rot_aspect,
                "raw_cells": _rotate_raw_cells(raw_cells_0, rot_idx), "corrected_cells": corrected_cells_rot,
                "found": mapped_found, "missing": [w for w in clean_words if w not in mapped_found],
                "word_results": word_results, "mean_confidence": mean_conf, "min_confidence": float(np.min(conf_grid)),
            }
        if len(found) == target_count and exact_count == target_count:
            break
    return best_result


def save_low_confidence_report(solution: dict, true_grid: Optional[List[List[str]]] = None, top_n: int = 5, output_path: str = "low_confidence_candidates_report.png", show: bool = False):
    cands_grid, raw_cells = solution["candidates_grid"], solution["raw_cells"]
    corrected_cells = solution.get("corrected_cells", set())
    cell_items = []
    for r in range(len(cands_grid)):
        for c in range(len(cands_grid[0])):
            cands = cands_grid[r][c]
            top1_ch, top1_sc = cands[0]
            margin = top1_sc - (cands[1][1] if len(cands) > 1 else 0.0)
            is_error = (top1_ch != true_grid[r][c].strip().upper()) if true_grid is not None else ((r, c) in corrected_cells)
            cell_items.append(((top1_sc + margin, 0 if is_error else 1), r, c, cands, raw_cells[r][c], is_error))
    cell_items.sort(key=lambda x: x[0])
    selected = sorted(cell_items[:top_n], key=lambda x: (0 if x[5] else 1, x[0]))

    fig, axes = plt.subplots(1, len(selected), figsize=(2.35 * len(selected), 3.6), dpi=200)
    if len(selected) == 1:
        axes = [axes]
    fig.patch.set_facecolor("white")
    plt.subplots_adjust(left=0.03, right=0.97, top=0.92, bottom=0.14, wspace=0.08)
    for ax, (_, r, c, cands, cell_img, is_error) in zip(axes, selected):
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
        ax.add_patch(patches.Rectangle((0.0, 0.0), 1.0, 1.0, facecolor="#F2F7FD", edgecolor="#CBD5E1", linewidth=1.0, zorder=0))
        ax.add_patch(patches.Rectangle((0.0, 0.965), 1.0, 0.035, facecolor=("#F58220" if is_error else "#0F2C59"), edgecolor="none", zorder=2))
        ax.imshow(cell_img, cmap="gray", vmin=0, vmax=255, extent=[0.18, 0.82, 0.44, 0.92], aspect="auto", zorder=1)
        for idx, (ch, sc) in enumerate(cands[:3]):
            y = [0.33, 0.21, 0.09][idx]
            ax.text(0.10, y, f"{idx + 1}.", fontsize=12, color="#334155", va="center", ha="left")
            ax.text(0.35, y, ch, fontsize=13, fontweight="bold", color="#0F2C59", va="center", ha="center")
            ax.text(0.90, y, f"{sc:.2f}", fontsize=12, color="#1E293B", va="center", ha="right")

    orange_cnt = sum(1 for item in selected if item[5])
    caption = f"Top-3 Candidates for the {len(selected)} lowest-confidence cells (Orange bar: {orange_cnt} misread / tolerant-corrected; Navy bar: rank-1 correct)"
    fig.text(0.5, 0.04, caption, ha="center", va="center", fontsize=9.5, color="#475569")
    fig.savefig(output_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.show() if show else plt.close(fig)
    print(f"Saved Low-Confidence Candidates Report: {output_path}")
    return output_path


def format_solution_report(solution: dict, words: List[str]):
    lines = [
        "=" * 68,
        f"T3 EVAL | Rot: {solution['rotation_deg']} deg | Found: {len(solution['found'])}/{len(words)} | Mean Conf: {solution['mean_confidence']:.3f} | Min Conf: {solution['min_confidence']:.3f}",
        "-" * 68,
        "Recognized Grid:",
    ]
    rtl = solution.get("lang") == "ar"  # Arabic paper is read right-to-left: print each row as it looks on the paper
    lines.extend(f"  Row {r:02d}: " + " ".join(reversed(row) if rtl else row) for r, row in enumerate(solution["letter_grid"]))
    lines.extend(["-" * 68, "Per-Word Search Results:"])
    word_results = solution.get("word_results", {})
    for raw_w in words:
        w = raw_w.strip().upper()
        entry = word_results.get(w, {"found": w in solution["found"], "matches": solution["found"].get(w, [])})
        if not entry["found"]:
            lines.append(f"  [MISS] {w:<12} | Not Found")
            continue
        for occ_idx, m in enumerate(entry["matches"], start=1):
            occ_tag = f"(#{occ_idx})" if len(entry["matches"]) > 1 else "    "
            if m["mismatches"] == 0:
                status_str = "EXACT"
            else:
                sub_desc = ", ".join(f"{s['read_as']}->{s['corrected_to']}(cand#{s['candidate_rank']})" for s in m["substitutions"])
                status_str = f"FOUND_WITH_DOUBT [{sub_desc}]"
            lines.append(f"  [OK]   {w:<12}{occ_tag} | {m['start']} -> {m['end']} | Dir: {m['dir_name']:<2} | {status_str} | Conf: {m['confidence']:.3f}")
    lines.append("=" * 68)
    return "\n".join(lines)

def save_solution_report(
    solution: dict,
    words: List[str],
    output_path: str = "./res/t3_solution_report.json",
) -> dict:
    rtl = solution.get("lang") == "ar"
    recognized_grid = [
        " ".join(reversed(row) if rtl else row)
        for row in solution["letter_grid"]
    ]

    word_results = solution.get("word_results", {})
    per_word = {}

    for raw_w in words:
        w = raw_w.strip().upper()
        entry = word_results.get(
            w,
            {"found": w in solution["found"], "matches": solution["found"].get(w, [])},
        )
        if not entry["found"]:
            per_word[w] = {"found": False, "matches": []}
            continue

        matches = []
        for m in entry["matches"]:
            matches.append({
                "start": [int(m["start"][0]), int(m["start"][1])],
                "end": [int(m["end"][0]), int(m["end"][1])],
                "direction": m["dir_name"],
                "status": "EXACT" if m["mismatches"] == 0 else "FOUND_WITH_DOUBT",
                "mismatches": int(m["mismatches"]),
                "confidence": round(float(m["confidence"]), 3),
                "substitutions": [
                    {
                        "read_as": s["read_as"],
                        "corrected_to": s["corrected_to"],
                        "candidate_rank": int(s["candidate_rank"]),
                    }
                    for s in m.get("substitutions", [])
                ],
            })
        per_word[w] = {"found": True, "matches": matches}

    report = {
        "lang": solution.get("lang", "en"),
        "rotation_deg": int(solution["rotation_deg"]),
        "found_count": len(solution["found"]),
        "total_words": len(words),
        "mean_confidence": round(float(solution["mean_confidence"]), 3),
        "min_confidence": round(float(solution["min_confidence"]), 3),
        "recognized_grid": recognized_grid,
        "word_results": per_word,
    }

    save_json(report, output_path)

    return report

def evaluate_confusion_matrix(true_grid: List[List[str]], pred_grid: List[List[str]], print_report: bool = True, labels: Optional[List[str]] = None):
    labels = labels or list(string.ascii_uppercase)
    idx_map = {ch: i for i, ch in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    total, correct, pair_counts = 0, 0, {}
    for r in range(len(true_grid)):
        for c in range(len(true_grid[0])):
            t, p = true_grid[r][c].strip().upper(), pred_grid[r][c].strip().upper()
            if t not in idx_map:
                continue
            total += 1
            if t == p:
                correct += 1
            else:
                pair_counts[(t, p)] = pair_counts.get((t, p), 0) + 1
            if p in idx_map:
                cm[idx_map[t], idx_map[p]] += 1
    accuracy = correct / max(total, 1)
    top_errors = sorted(pair_counts.items(), key=lambda kv: -kv[1])[:10]
    if print_report:
        print("=" * 68)
        print(f"CONFUSION MATRIX EVAL | Accuracy: {accuracy:.2%} ({correct}/{total})")
        print("-" * 68)
        print("Top Confused Letter Pairs (True -> Pred : Count):")
        if top_errors:
            for (t, p), cnt in top_errors:
                print(f"  {t} -> {p} : {cnt}")
        else:
            print("  None (100% accuracy)")
        print("=" * 68)
    return {"accuracy": accuracy, "total": total, "correct": correct, "confusion_matrix": cm, "labels": labels, "top_errors": top_errors}


def save_confusion_matrix_report(true_grid: List[List[str]], pred_grid: List[List[str]], output_path: str = "confusion_matrix_report.png", show: bool = False, labels: Optional[List[str]] = None):
    res = evaluate_confusion_matrix(true_grid, pred_grid, print_report=True, labels=labels)
    detailed_errors = [
        {"coord": (r, c), "true": true_grid[r][c].strip().upper(), "pred": pred_grid[r][c].strip().upper()}
        for r in range(len(true_grid)) for c in range(len(true_grid[0]))
        if true_grid[r][c].strip().upper() != pred_grid[r][c].strip().upper()
    ]
    print(f"Detailed Cell Errors (showing up to 10 of {len(detailed_errors)}):")
    for idx, err in enumerate(detailed_errors[:10], start=1):
        print(f"  {idx}. Cell {err['coord']}: True='{err['true']}' -> Pred='{err['pred']}'")

    cm = res["confusion_matrix"]
    active = np.where((cm.sum(axis=0) + cm.sum(axis=1)) > 0)[0]
    cm_sub, active_labels = cm[np.ix_(active, active)], [res["labels"][i] for i in active]
    fig, ax = plt.subplots(figsize=(8, 7), dpi=180)
    im = ax.imshow(cm_sub, cmap="Blues")
    ax.set_xticks(range(len(active_labels))); ax.set_yticks(range(len(active_labels)))
    ax.set_xticklabels(active_labels, fontsize=9); ax.set_yticklabels(active_labels, fontsize=9)
    ax.set_xlabel("Predicted Letter"); ax.set_ylabel("True Letter")
    ax.set_title(f"Letter Reader Confusion Matrix (Acc: {res['accuracy']:.1%})")
    for i in range(len(active_labels)):
        for j in range(len(active_labels)):
            val = cm_sub[i, j]
            if val > 0:
                ax.text(j, i, str(val), ha="center", va="center", color=("white" if val > cm_sub.max() * 0.5 else "black"), fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.show() if show else plt.close(fig)
    print(f"Saved Confusion Matrix figure: {output_path}")
    res["detailed_errors"] = detailed_errors

    return res